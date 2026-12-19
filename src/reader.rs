//! SOFA file reader for HRTF data.
//!
//! This module provides the primary API for reading `HRTF` filters from
//! `SOFA` files (Spatially Oriented Format for Acoustics).
//!
//! # Examples
//!
//! Open a SOFA file with default options:
//!
//! ```no_run
//! use sofar::reader::Sofar;
//!
//! let sofa = Sofar::open("path/to/file.sofa").unwrap();
//! let mut filter = sofa.new_filter();
//!
//! sofa.filter(0.0, 1.0, 0.0, &mut filter);
//! ```
//!
//! Open with custom options:
//!
//! ```no_run
//! use sofar::reader::OpenOptions;
//!
//! let sofa = OpenOptions::new()
//!     .sample_rate(44100.0)
//!     .open("path/to/file.sofa")
//!     .unwrap();
//! ```
//!
//! Open from in-memory bytes:
//!
//! ```no_run
//! use sofar::reader::Sofar;
//!
//! let data = std::fs::read("path/to/file.sofa").unwrap();
//! let sofa = Sofar::open_data(&data).unwrap();
//! ```

use std::path::Path;

use crate::sofa::{Neighborhood, copy_measurement, interpolate, normalize, resample, validate};

const DEFAULT_NORMALIZED: bool = true;
const DEFAULT_SAMPLE_RATE: f32 = 48000.0;
const DEFAULT_NEIGHBOR_ANGLE_STEP: f32 = 0.5;
const DEFAULT_NEIGHBOR_RADIUS_STEP: f32 = 0.01;

#[derive(thiserror::Error, Debug)]
#[non_exhaustive]
pub enum Error {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Parse error: {0}")]
    Parse(#[from] crate::sofa::Error),
    #[error("Invalid format")]
    InvalidFormat,
    #[error("Failed to build spatial lookup")]
    LookupBuildFailed,
    #[error("Resampling failed: {0}")]
    ResampleFailed(String),
}

/// Options for opening SOFA files.
#[derive(Clone, Debug)]
pub struct OpenOptions {
    sample_rate: f32,
    neighbor_angle_step: f32,
    neighbor_radius_step: f32,
    normalized: bool,
}

impl OpenOptions {
    /// Create a new set of open options with defaults.
    ///
    /// Default values:
    /// - `sample_rate`: 48000.0
    /// - `neighbor_angle_step`: 0.5°
    /// - `neighbor_radius_step`: 0.01m
    /// - `normalized`: true
    ///
    /// # Example
    ///
    /// ```no_run
    /// use sofar::reader::OpenOptions;
    ///
    /// let sofa = OpenOptions::new()
    ///     .sample_rate(44100.0)
    ///     .normalized(true)
    ///     .open("path/to/file.sofa")
    ///     .unwrap();
    /// ```
    pub fn new() -> Self {
        Default::default()
    }

    /// Set sampling rate of HRTF data. If requested sampling rate is different
    /// than what is in a SOFA file, the data will be resampled. Default value
    /// is 48_000.0.
    pub fn sample_rate(&mut self, sample_rate: f32) -> &mut Self {
        self.sample_rate = sample_rate;
        self
    }

    /// Neighbor search angle step measured in degrees. Default value is 0.5.
    pub fn neighbor_angle_step(&mut self, neighbor_angle_step: f32) -> &mut Self {
        self.neighbor_angle_step = neighbor_angle_step;
        self
    }

    /// Neighbor search radius step measured in meters. Default value is 0.01.
    pub fn neighbor_radius_step(&mut self, neighbor_radius_step: f32) -> &mut Self {
        self.neighbor_radius_step = neighbor_radius_step;
        self
    }

    /// Apply normalization upon opening a SOFA file. Default value is `true`
    pub fn normalized(&mut self, normalized: bool) -> &mut Self {
        self.normalized = normalized;
        self
    }

    /// Open a SOFA file at `path` with open options specified in `self`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use sofar::reader::OpenOptions;
    ///
    /// let sofa = OpenOptions::new()
    ///     .sample_rate(44100.0)
    ///     .open("path/to/file.sofa")
    ///     .unwrap();
    /// ```
    pub fn open<P: AsRef<Path>>(&self, path: P) -> Result<Sofar, Error> {
        let data = std::fs::read(path)?;
        self.open_data(&data)
    }

    /// Open a SOFA file from in-memory bytes with open options specified in `self`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use sofar::reader::OpenOptions;
    ///
    /// let data = std::fs::read("path/to/file.sofa").unwrap();
    /// let sofa = OpenOptions::new()
    ///     .open_data(&data)
    ///     .unwrap();
    /// ```
    pub fn open_data<B: AsRef<[u8]>>(&self, bytes: B) -> Result<Sofar, Error> {
        let mut hrtf = Hrtf::from_bytes(bytes.as_ref())?;

        // Convert all position arrays to cartesian coordinates.
        // SOFA files may store positions in spherical coordinates.
        hrtf.convert_to_cartesian();

        // Validate (log warnings but don't fail)
        if let Err(e) = validate(&hrtf) {
            log::warn!("SOFA validation: {}", e);
        }

        // Resample if needed
        let original_rate = hrtf.sample_rate();
        if (original_rate - self.sample_rate).abs() > 0.1 {
            resample(&mut hrtf, self.sample_rate).map_err(Error::ResampleFailed)?;
        }

        // Normalize if requested
        if self.normalized {
            let _ = normalize(&mut hrtf);
        }

        // Build spatial lookup
        let lookup = Lookup::new(&hrtf).ok_or(Error::LookupBuildFailed)?;

        // Build neighborhood for interpolation
        let neighborhood = Neighborhood::new(
            &hrtf,
            &lookup,
            self.neighbor_angle_step,
            self.neighbor_radius_step,
        );

        let filter_len = hrtf.filter_len();

        Ok(Sofar {
            hrtf,
            lookup,
            neighborhood,
            filter_len,
        })
    }
}

impl Default for OpenOptions {
    fn default() -> Self {
        OpenOptions {
            sample_rate: DEFAULT_SAMPLE_RATE,
            neighbor_angle_step: DEFAULT_NEIGHBOR_ANGLE_STEP,
            neighbor_radius_step: DEFAULT_NEIGHBOR_RADIUS_STEP,
            normalized: DEFAULT_NORMALIZED,
        }
    }
}

pub use crate::filter::Filter;
pub use crate::sofa::{Hrtf, Lookup};

/// SOFA reader providing access to HRTF filter data.
///
/// Wraps parsed HRTF data with spatial lookup and neighbor interpolation.
/// Use [`OpenOptions`] for fine-grained control, or the convenience methods
/// [`Sofar::open`] and [`Sofar::open_data`].
pub struct Sofar {
    hrtf: Hrtf,
    lookup: Lookup,
    neighborhood: Neighborhood,
    filter_len: usize,
}

impl Sofar {
    /// Open a SOFA file with the default open options.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use sofar::reader::Sofar;
    ///
    /// let sofa = Sofar::open("path/to/file.sofa").unwrap();
    /// println!("Filter length: {}", sofa.filter_len());
    /// ```
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Sofar, Error> {
        OpenOptions::new().open(path)
    }

    /// Open a SOFA file from in-memory bytes with the default open options.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use sofar::reader::Sofar;
    ///
    /// let data = std::fs::read("path/to/file.sofa").unwrap();
    /// let sofa = Sofar::open_data(&data).unwrap();
    /// ```
    pub fn open_data<B: AsRef<[u8]>>(bytes: B) -> Result<Sofar, Error> {
        OpenOptions::new().open_data(bytes)
    }

    /// Get the filter length (number of IR taps per channel).
    pub fn filter_len(&self) -> usize {
        self.filter_len
    }

    /// Allocate a zeroed stereo filter sized for this reader after any resampling.
    ///
    /// Reuse it across calls to [`Self::filter`] and [`Self::filter_nointerp`].
    pub fn new_filter(&self) -> Filter {
        Filter::new(self.filter_len())
    }

    /// Get the HRTF filter for a given cartesian position using interpolation.
    ///
    /// Uses inverse distance weighting to combine the nearest measurement with
    /// up to 6 directional neighbors for smooth spatial transitions.
    /// Nonzero positions outside the measured radius range are clamped to its
    /// nearest boundary before interpolation, preserving their direction.
    ///
    /// Writes directly into `filter` without allocating. Each channel is
    /// truncated or zero-padded to fit its buffer.
    ///
    /// # Arguments
    ///
    /// * `x` - Forward/backward position in meters
    /// * `y` - Left/right position in meters
    /// * `z` - Up/down position in meters
    /// * `filter` - Output filter to fill with interpolated IR data
    ///
    /// # Example
    ///
    /// ```no_run
    /// use sofar::reader::Sofar;
    ///
    /// let sofa = Sofar::open("path/to/file.sofa").unwrap();
    /// let mut filter = sofa.new_filter();
    ///
    /// // Get filter for a source 1 meter in front
    /// sofa.filter(1.0, 0.0, 0.0, &mut filter);
    /// ```
    pub fn filter(&self, x: f32, y: f32, z: f32, filter: &mut Filter) {
        let mut position = [x, y, z];
        let delays = self
            .lookup
            .find_mut(&mut position)
            .and_then(|idx| interpolate(&self.hrtf, &self.neighborhood, idx, &position, filter));

        self.finish_filter(filter, delays);
    }

    /// Get the HRTF filter for a given position without interpolation.
    ///
    /// Returns the nearest measurement without blending with neighbors.
    /// Faster than [`filter`](Sofar::filter) but may produce audible
    /// discontinuities when the source position changes.
    /// Like [`filter`](Sofar::filter), this reuses both buffers without allocating.
    pub fn filter_nointerp(&self, x: f32, y: f32, z: f32, filter: &mut Filter) {
        let delays = self
            .lookup
            .find(&[x, y, z])
            .and_then(|idx| copy_measurement(&self.hrtf, idx, filter));

        self.finish_filter(filter, delays);
    }

    /// Convert sample delays to seconds, or silence both ears if lookup failed.
    fn finish_filter(&self, filter: &mut Filter, delays: Option<(f32, f32)>) {
        let Some((left, right)) = delays else {
            filter.left.fill(0.0);
            filter.right.fill(0.0);
            filter.ldelay = 0.0;
            filter.rdelay = 0.0;
            return;
        };

        let sample_rate = self.hrtf.sample_rate();
        filter.ldelay = left / sample_rate;
        filter.rdelay = right / sample_rate;
    }

    /// Get access to the underlying HRTF data.
    pub fn hrtf(&self) -> &Hrtf {
        &self.hrtf
    }

    /// Get access to the spatial lookup.
    pub fn lookup(&self) -> &Lookup {
        &self.lookup
    }

    /// Get the sample rate.
    pub fn sample_rate(&self) -> f32 {
        self.hrtf.sample_rate()
    }

    /// Get the longest per-ear delay of any filter from this file, in seconds.
    ///
    /// Interpolated delays are weighted averages of measured delays, so they
    /// never exceed this value. Pass it to
    /// [`RendererBuilder::with_max_delay`](crate::render::RendererBuilder::with_max_delay)
    /// for files with finite, nonnegative delays. For files with negative
    /// delays, leave renderer delays disabled.
    ///
    /// SOFA delays may include propagation delay, so this can be much longer
    /// than interaural time differences, which stay below about 1 ms.
    pub fn max_delay(&self) -> f32 {
        let max_samples = self
            .hrtf
            .data_delay
            .values
            .iter()
            .copied()
            .fold(0.0, f32::max);

        max_samples / self.sample_rate()
    }

    /// Get the number of measurements.
    pub fn num_measurements(&self) -> u32 {
        self.hrtf.m()
    }
}
