//! SOFA/HRTF file reader.
//!
//! Reads SOFA files and extracts HRTF, Head-Related Transfer Function, data.

use std::collections::HashMap;
use std::path::Path;

use crate::hdf::{self, DataObject, DataType, ParsedHdf};

use super::error::{Error, Result};
use super::types::{Array, Dimensions};

/// How the flattened `Data.Delay` values map measurements to receiver delays.
#[derive(Debug, Clone, Copy, Default)]
enum DelayLayout {
    /// One I × R row shared by every measurement.
    #[default]
    GlobalReceivers,
    /// One row per measurement, with either a shared delay or one delay per receiver.
    MeasurementRows { width: usize },
}

/// HRTF data loaded from a SOFA file.
///
/// Contains the spatial audio impulse response data along with position
/// information for head-related transfer function processing.
#[derive(Debug, Clone)]
pub struct Hrtf {
    /// SOFA dimensions: I, C, R, E, N, M
    dimensions: Dimensions,

    /// Listener position. I × C elements.
    pub listener_position: Array,
    /// Receiver positions relative to listener. R × C × I elements.
    pub receiver_position: Array,
    /// Source positions for each measurement. M × C elements.
    pub source_position: Array,
    /// Emitter positions. E × C × I elements.
    pub emitter_position: Array,
    /// Listener up vector. I × C elements.
    pub listener_up: Array,
    /// Listener view direction. I × C elements.
    pub listener_view: Array,

    /// Impulse response data. M × R × N elements.
    pub data_ir: Array,
    /// Sampling rates
    pub data_sampling_rate: Array,
    /// Delay samples, usually one receiver row (I × R) or one row per measurement (M × R).
    pub data_delay: Array,
    delay_layout: DelayLayout,

    /// File-level attributes
    pub attributes: HashMap<String, String>,
}

impl Hrtf {
    /// Load HRTF from a SOFA file.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or is not a valid SOFA file.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let data = std::fs::read(path)?;
        Self::from_bytes(&data)
    }

    /// Load HRTF from bytes.
    ///
    /// # Errors
    ///
    /// Returns an error if the data is not a valid SOFA file.
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let parsed = hdf::parse_with_children(data)?;
        Self::from_parsed_hdf(&parsed)
    }

    /// Build HRTF from a parsed HDF5 file.
    fn from_parsed_hdf(parsed: &ParsedHdf<'_>) -> Result<Self> {
        let root = &parsed.root;

        // Check for SOFA convention attribute
        let conventions = root
            .parsed_attributes
            .iter()
            .find(|a| a.name == "Conventions")
            .and_then(|a| a.value.as_ref())
            .ok_or(Error::InvalidFormat)?;

        if conventions != "SOFA" {
            return Err(Error::InvalidFormat);
        }

        // Build attributes map
        let attributes: HashMap<String, String> = root
            .parsed_attributes
            .iter()
            .filter_map(|a| a.value.as_ref().map(|v| (a.name.clone(), v.clone())))
            .collect();

        let (dimensions, data_ir) = Self::parse_ir(parsed)?;

        // Parse arrays from child objects
        let listener_position = Self::parse_array(parsed, "ListenerPosition").unwrap_or_default();
        let receiver_position = Self::parse_array(parsed, "ReceiverPosition").unwrap_or_default();
        let source_position = Self::parse_array(parsed, "SourcePosition").unwrap_or_default();
        let emitter_position = Self::parse_array(parsed, "EmitterPosition").unwrap_or_default();
        let listener_up = Self::parse_array(parsed, "ListenerUp").unwrap_or_default();
        let listener_view = Self::parse_array(parsed, "ListenerView").unwrap_or_default();
        let data_sampling_rate = Self::parse_array(parsed, "Data.SamplingRate").unwrap_or_default();
        let (data_delay, delay_layout) = Self::array_object(parsed, "Data.Delay")
            .and_then(|obj| Self::decode_delays(&obj, dimensions))
            .unwrap_or_default();

        Ok(Self {
            dimensions,
            listener_position,
            receiver_position,
            source_position,
            emitter_position,
            listener_up,
            listener_view,
            data_ir,
            data_sampling_rate,
            data_delay,
            delay_layout,
            attributes,
        })
    }

    /// Check the required dimension names, then read the shape and taps from `Data.IR`.
    fn parse_ir(parsed: &ParsedHdf<'_>) -> Result<(Dimensions, Array)> {
        let mut found = 0u8;

        // Check which dimensions exist
        for dir in &parsed.root.child_directories {
            if dir.name.len() == 1 {
                let ch = dir.name.chars().next().unwrap();
                match ch {
                    'I' => found |= 0x01,
                    'C' => found |= 0x02,
                    'R' => found |= 0x04,
                    'E' => found |= 0x08,
                    'N' => found |= 0x10,
                    'M' => found |= 0x20,
                    _ => {}
                }
            }
        }

        // Check all required dimensions are present
        if found != 0x3F {
            for (mask, name) in [
                (0x01, 'I'),
                (0x02, 'C'),
                (0x04, 'R'),
                (0x08, 'E'),
                (0x10, 'N'),
                (0x20, 'M'),
            ] {
                if found & mask == 0 {
                    return Err(Error::MissingDimension(name));
                }
            }
        }

        let ir = parsed
            .get_child("Data.IR")
            .ok_or(Error::MissingArray("Data.IR"))?
            .map_err(|err| Error::Parse(format!("Data.IR: {err}")))?;

        Self::decode_ir(&ir)
    }

    /// Require a nonempty M × R × N dataspace and decode exactly one coefficient per element.
    fn decode_ir(ir: &DataObject) -> Result<(Dimensions, Array)> {
        let shape = ir.ds.dimension_size.as_slice();
        let invalid_shape = || Error::InvalidImpulseResponseShape(shape.to_vec());
        let &[m, r, n] = shape else {
            return Err(invalid_shape());
        };

        let expected = m
            .checked_mul(r)
            .and_then(|mr| mr.checked_mul(n))
            .and_then(|count| usize::try_from(count).ok())
            .filter(|&count| count != 0)
            .ok_or_else(invalid_shape)?;

        let width = ir.dt.size as usize;
        let actual = ir
            .data
            .len()
            .checked_div(width)
            .ok_or(Error::UnsupportedDataType("Data.IR"))?;

        if actual != expected {
            return Err(Error::InvalidArraySize {
                name: "Data.IR",
                expected,
                actual,
            });
        }

        if !ir.data.len().is_multiple_of(width) {
            return Err(Error::Parse(
                "Data.IR contains a partial coefficient".into(),
            ));
        }

        let data_ir = Self::data_object_to_array(ir)
            .filter(|array| array.len() == expected)
            .ok_or(Error::UnsupportedDataType("Data.IR"))?;

        let dimensions = Dimensions {
            i: 1,
            c: 3,
            e: 1,
            m: m as u32,
            r: r as u32,
            n: n as u32,
        };

        Ok((dimensions, data_ir))
    }

    /// Extract dimension value from a data object.
    ///
    /// Dimensions are stored either as:
    /// 1. A netCDF dimension attribute: "This is a netCDF dimension but not a netCDF variable. N"
    /// 2. As a scalar value in the data
    #[allow(dead_code)] // May be useful for future dimension parsing improvements
    fn extract_dimension_value(obj: &DataObject) -> Result<u32> {
        // Check for netCDF dimension attribute
        for attr in &obj.parsed_attributes {
            if attr.name == "NAME"
                && let Some(value) = &attr.value
                && value.starts_with("This is a netCDF dimension")
            {
                // Extract number from end of string
                let num_str: String = value
                    .chars()
                    .rev()
                    .take_while(|c| c.is_ascii_digit())
                    .collect();
                let num_str: String = num_str.chars().rev().collect();
                if let Ok(n) = num_str.parse::<u32>() {
                    return Ok(n);
                }
            }
        }

        // Fall back to reading from data (single u64 or u32)
        if !obj.data.is_empty() {
            if obj.data.len() >= 8 {
                let bytes: [u8; 8] = obj.data[0..8].try_into().unwrap();
                return Ok(u64::from_le_bytes(bytes) as u32);
            } else if obj.data.len() >= 4 {
                let bytes: [u8; 4] = obj.data[0..4].try_into().unwrap();
                return Ok(u32::from_le_bytes(bytes));
            }
        }

        // Default fallback based on SOFA spec
        Ok(1)
    }

    /// Parse an array from a named child object.
    fn parse_array(parsed: &ParsedHdf<'_>, name: &str) -> Option<Array> {
        Self::data_object_to_array(&Self::array_object(parsed, name)?)
    }

    /// Read an optional dataset, retaining its dataspace until decoding is complete.
    fn array_object(parsed: &ParsedHdf<'_>, name: &str) -> Option<DataObject> {
        parsed
            .get_child(name)?
            .inspect_err(|err| log::debug!("Failed to parse array '{name}': {err:?}"))
            .ok()
    }

    /// Use the dataspace to distinguish I × R from M × 1 even when M equals R.
    /// Fall back to the element count for flattened delay arrays.
    fn decode_delays(obj: &DataObject, dims: Dimensions) -> Option<(Array, DelayLayout)> {
        let delays = Self::data_object_to_array(obj)?;
        let m = u64::from(dims.m);
        let r = u64::from(dims.r);
        let len = delays.len() as u64;

        let layout = match obj.ds.dimension_size.as_slice() {
            [1, width, ..] if *width == r && len == r => DelayLayout::GlobalReceivers,
            [rows, width] if *rows == m && (*width == 1 || *width == r) => {
                DelayLayout::MeasurementRows {
                    width: *width as usize,
                }
            }
            _ if len == m => DelayLayout::MeasurementRows { width: 1 },
            _ if len >= m * r => DelayLayout::MeasurementRows { width: r as usize },
            _ => DelayLayout::GlobalReceivers,
        };

        Some((delays, layout))
    }

    /// Convert a DataObject to an Array of f32 values.
    fn data_object_to_array(obj: &DataObject) -> Option<Array> {
        if obj.data.is_empty() {
            return None;
        }

        // Build attributes map
        let attributes: HashMap<String, String> = obj
            .parsed_attributes
            .iter()
            .filter_map(|a| a.value.as_ref().map(|v| (a.name.clone(), v.clone())))
            .collect();

        // Convert data based on type
        let values = Self::convert_data_to_f32(&obj.data, &obj.dt)?;

        Some(Array { values, attributes })
    }

    /// Convert raw bytes to f32 values based on data type.
    fn convert_data_to_f32(data: &[u8], dt: &DataType) -> Option<Vec<f32>> {
        let class = dt.class_and_version & 0x0F;

        match class {
            // Float type
            1 => {
                let Some(hdf::DataFormat::Float { bit_precision, .. }) = dt.data_fmt else {
                    return None;
                };

                // HDF5 uses bits 6 and 0 for float byte order; VAX is neither LE nor BE.
                let byte_order = dt.class_bit_field & 0x41;

                match (bit_precision, byte_order) {
                    (32, 0) => Some(decode_floats(data, f32::from_le_bytes)),
                    (32, 1) => Some(decode_floats(data, f32::from_be_bytes)),
                    (64, 0) => Some(decode_floats(data, |b| f64::from_le_bytes(b) as f32)),
                    (64, 1) => Some(decode_floats(data, |b| f64::from_be_bytes(b) as f32)),
                    _ => None,
                }
            }
            // Integer type
            0 => {
                let size = dt.size as usize;
                if size == 8 {
                    // i64/u64 - convert to f32
                    let count = data.len() / 8;
                    let mut values = Vec::with_capacity(count);
                    for i in 0..count {
                        let bytes: [u8; 8] = data[i * 8..(i + 1) * 8].try_into().ok()?;
                        values.push(i64::from_le_bytes(bytes) as f32);
                    }
                    Some(values)
                } else if size == 4 {
                    // i32/u32 - convert to f32
                    let count = data.len() / 4;
                    let mut values = Vec::with_capacity(count);
                    for i in 0..count {
                        let bytes: [u8; 4] = data[i * 4..(i + 1) * 4].try_into().ok()?;
                        values.push(i32::from_le_bytes(bytes) as f32);
                    }
                    Some(values)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    // Accessors for dimensions

    /// Number of measurements (HRTF filter positions).
    pub fn m(&self) -> u32 {
        self.dimensions.m
    }

    /// Number of samples per measurement (filter length).
    pub fn n(&self) -> u32 {
        self.dimensions.n
    }

    /// Number of receivers (typically 2 for binaural).
    pub fn r(&self) -> u32 {
        self.dimensions.r
    }

    /// Number of emitters.
    pub fn e(&self) -> u32 {
        self.dimensions.e
    }

    /// Get the sampling rate.
    pub fn sample_rate(&self) -> f32 {
        self.data_sampling_rate
            .values
            .first()
            .copied()
            .unwrap_or(48000.0)
    }

    /// Return the left and right delay in samples for a measurement.
    pub(super) fn delays_at(&self, measurement: usize) -> (f32, f32) {
        let values = &self.data_delay.values;
        let row = match self.delay_layout {
            DelayLayout::GlobalReceivers => values.get(..self.r() as usize),
            DelayLayout::MeasurementRows { width } => values.chunks_exact(width).nth(measurement),
        };

        match row {
            Some(&[left, right, ..]) => (left, right),
            Some(&[delay]) => (delay, delay),
            _ => (0.0, 0.0),
        }
    }

    /// Return a position-independent delay pair, if there are no measurement delays to blend.
    pub(super) fn global_delays(&self) -> Option<(f32, f32)> {
        match self.delay_layout {
            DelayLayout::GlobalReceivers => Some(self.delays_at(0)),
            DelayLayout::MeasurementRows { .. } => None,
        }
    }

    /// Get the filter length in samples.
    pub fn filter_len(&self) -> usize {
        self.dimensions.n as usize
    }

    /// Get the dimensions.
    pub fn dimensions(&self) -> &Dimensions {
        &self.dimensions
    }

    /// Get an attribute value by name.
    pub fn get_attribute(&self, name: &str) -> Option<&str> {
        self.attributes.get(name).map(|s| s.as_str())
    }

    /// Set the filter length (N dimension).
    pub(crate) fn set_n(&mut self, n: u32) {
        self.dimensions.n = n;
    }

    /// Set the sample rate.
    pub(crate) fn set_sample_rate(&mut self, rate: f32) {
        if self.data_sampling_rate.values.is_empty() {
            self.data_sampling_rate.values.push(rate);
        } else {
            self.data_sampling_rate.values[0] = rate;
        }
    }

    /// Convert all position arrays from spherical to cartesian coordinates.
    ///
    /// This matches the C library's `mysofa_tocartesian` behavior. Each array
    /// is converted only if its "Type" attribute is "spherical".
    pub(crate) fn convert_to_cartesian(&mut self) {
        convert_array_to_cartesian_if_spherical(&mut self.source_position);
        convert_array_to_cartesian_if_spherical(&mut self.receiver_position);
        convert_array_to_cartesian_if_spherical(&mut self.emitter_position);
        convert_array_to_cartesian_if_spherical(&mut self.listener_position);
        convert_array_to_cartesian_if_spherical(&mut self.listener_view);
        convert_array_to_cartesian_if_spherical(&mut self.listener_up);
    }
}

/// Decode fixed-width floating-point elements with the dataset's byte order.
fn decode_floats<const N: usize>(data: &[u8], decode: impl Fn([u8; N]) -> f32) -> Vec<f32> {
    let (elements, _) = data.as_chunks::<N>();
    elements.iter().copied().map(decode).collect()
}

/// Convert an array's values from spherical to cartesian if its "Type"
/// attribute indicates spherical coordinates. Updates the attribute to
/// "cartesian" after conversion.
fn convert_array_to_cartesian_if_spherical(array: &mut super::types::Array) {
    let coord_type = array.get_attribute("Type");

    match coord_type {
        Some("cartesian") | None => return,
        Some("spherical") => {}
        Some(other) => {
            log::warn!("Unknown coordinate type: {other}, assuming cartesian");
            return;
        }
    }

    super::coords::convert_array_to_cartesian(&mut array.values);
    array
        .attributes
        .insert("Type".to_string(), "cartesian".to_string());
    array
        .attributes
        .insert("Units".to_string(), "meter".to_string());
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    /// Parse the bundled 8 × 2 × 16 impulse set before SOFA-level validation.
    fn parsed_impulse_fixture() -> ParsedHdf<'static> {
        hdf::parse_with_children(include_bytes!("../../tests/data/sofasonix_netcdf4.sofa")).unwrap()
    }

    /// Missing coefficients cannot be replaced with a nominal one-tap filter.
    #[test]
    fn missing_data_ir_is_rejected() {
        let mut file = parsed_impulse_fixture();
        file.root
            .child_directories
            .retain(|dir| dir.name != "Data.IR");

        assert_matches!(
            Hrtf::from_parsed_hdf(&file),
            Err(Error::MissingArray("Data.IR"))
        );
    }

    /// A correctly shaped dataset with nonnumeric elements is not a silent FIR.
    #[test]
    fn unsupported_data_ir_type_is_rejected() {
        let mut ir = parsed_impulse_fixture()
            .get_child("Data.IR")
            .unwrap()
            .unwrap();
        ir.dt = DataType {
            class_and_version: 0x13, // HDF5 fixed-length string
            size: 8,
            ..Default::default()
        };
        ir.data.fill(b'A');

        assert_matches!(
            Hrtf::decode_ir(&ir),
            Err(Error::UnsupportedDataType("Data.IR"))
        );
    }

    /// All taps declared by the dataspace must be present in the payload.
    #[test]
    fn incomplete_data_ir_is_rejected() {
        let mut ir = parsed_impulse_fixture()
            .get_child("Data.IR")
            .unwrap()
            .unwrap();
        ir.data.truncate(ir.data.len() - 8);

        assert_matches!(
            Hrtf::decode_ir(&ir),
            Err(Error::InvalidArraySize {
                name: "Data.IR",
                expected: 256,
                actual: 255
            })
        );
    }

    /// An M × 1 column with the same two values as an I × R row is two mono delays.
    #[test]
    fn measurement_delay_column_shares_each_value_between_ears() {
        let bytes = include_bytes!("../../tests/data/netcdf4_global_delay.sofa");
        let file = hdf::parse_with_children(bytes).unwrap();
        let mut hrtf = Hrtf::from_parsed_hdf(&file).unwrap();

        let mut column = file.get_child("Data.Delay").unwrap().unwrap();
        column.ds.dimension_size.swap(0, 1);
        (hrtf.data_delay, hrtf.delay_layout) =
            Hrtf::decode_delays(&column, hrtf.dimensions).unwrap();

        assert_eq!(hrtf.delays_at(0), (3.0, 3.0));
        assert_eq!(hrtf.delays_at(1), (7.0, 7.0));
    }

    #[test]
    fn test_dimensions_validity() {
        let mut dims = Dimensions::default();
        assert!(!dims.is_valid());

        dims.i = 1;
        dims.c = 3;
        dims.r = 2;
        dims.e = 1;
        dims.n = 128;
        dims.m = 100;
        assert!(dims.is_valid());
    }

    #[test]
    fn test_hdf_parsing_debug() {
        let cwd = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        std::env::set_current_dir(cwd).unwrap();

        let data = std::fs::read("libmysofa-sys/libmysofa/tests/tester.sofa").unwrap();
        let parsed = crate::hdf::parse_with_children(&data).unwrap();

        println!("Root attributes:");
        for attr in &parsed.root.parsed_attributes {
            println!(
                "  {:?} (len={}) = {:?}",
                attr.name,
                attr.name.len(),
                attr.value
            );
        }

        println!("\nChild directories:");
        for dir in &parsed.root.child_directories {
            println!("  {} at {:#x}", dir.name, dir.address);
        }

        // Check that we have Conventions attribute
        let conventions = parsed
            .root
            .parsed_attributes
            .iter()
            .find(|a| a.name == "Conventions");
        assert!(conventions.is_some(), "Conventions attribute not found");
    }
}
