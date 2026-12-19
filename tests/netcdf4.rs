//! Regression tests for SOFA files written through netCDF4 / HDF5 1.14
//! (e.g. SOFASonix exports from the ASH Toolset).
//!
//! The fixture is a minimal SimpleFreeFieldHRIR set (M=8, R=2, N=16,
//! 48 kHz, unit impulses) written by SOFASonix 1.0.7 via netCDF4 4.9.3 /
//! HDF5 1.14.6. Its object headers use attribute creation order tracking
//! and end with gaps before the chunk checksum, which previously made
//! `SourcePosition` unparsable and `open` fail with `LookupBuildFailed`.

use sofar::reader::{Filter, OpenOptions};

fn fixture() -> String {
    format!(
        "{}/tests/data/sofasonix_netcdf4.sofa",
        env!("CARGO_MANIFEST_DIR")
    )
}

#[test]
fn open_netcdf4_written_sofa() {
    let sofa = OpenOptions::new()
        .sample_rate(48000.0)
        .open(fixture())
        .expect("open netCDF4-written SOFA");

    assert_eq!(sofa.filter_len(), 16);

    let mut filter = Filter::new(sofa.filter_len());
    sofa.filter(1.0, 0.0, 0.0, &mut filter);
    let energy: f32 = filter.left.iter().map(|x| x * x).sum();
    assert!(energy > 0.0, "front HRIR should not be silent");
}

/// At 48 kHz to 44.1 kHz, the FFT needs several 16-frame chunks before it emits output.
#[test]
fn resampling_short_hrir_preserves_impulse() {
    let sofa = OpenOptions::new()
        .sample_rate(44_100.0)
        .normalized(false)
        .open(fixture())
        .expect("resample 16-tap HRIR");

    assert_eq!(sofa.filter_len(), 15);

    let mut filter = Filter::new(sofa.filter_len());
    sofa.filter_nointerp(1.0, 0.0, 0.0, &mut filter);

    // The unit impulse at input tap 4 falls at output tap 3.675.
    assert!(
        filter.left[4] > 0.5,
        "missing left impulse: {:?}",
        filter.left
    );
    assert!(
        filter.right[4] > 0.5,
        "missing right impulse: {:?}",
        filter.right
    );
}

#[test]
fn parse_unlimited_dimension() {
    // The netCDF4 string dimension `S` is unlimited: its dataspace stores
    // the H5S_UNLIMITED sentinel as maximum size, which must not be
    // rejected by the dimension size sanity check.
    let data = std::fs::read(fixture()).unwrap();
    let parsed = sofar::hdf::parse_with_children(&data).unwrap();
    let s = parsed
        .get_child("S")
        .expect("S dimension present")
        .expect("S dimension parses");
    assert_eq!(s.ds.dimension_size.as_slice(), &[0]);
}

/// A netCDF4 re-export of the same impulses in 3 x 1 x 10 chunks.
/// `Data.IR` uses deflate alone. `ShuffledIR` declares shuffle then deflate;
/// three of its chunks were written with H5Dwrite_chunk masks 1, 2, and 3.
const CHUNK_FILTERS: &[u8] = include_bytes!("data/netcdf4_chunk_filters.sofa");

/// Deflate without byte shuffling must preserve every measured impulse.
#[test]
fn deflate_only_preserves_impulses() {
    let sofa = OpenOptions::new()
        .normalized(false)
        .open_data(CHUNK_FILTERS)
        .unwrap();

    let mut impulse = [0.0; 16];
    impulse[4] = 1.0;

    assert_eq!(sofa.hrtf().data_ir.values, impulse.repeat(8 * 2));
}

/// A chunk's mask skips filters by their position in the declared pipeline.
#[test]
fn shuffled_chunks_respect_skipped_filters() {
    let file = sofar::hdf::parse_with_children(CHUNK_FILTERS).unwrap();
    let deflated = file.get_child("Data.IR").unwrap().unwrap();
    let shuffled = file.get_child("ShuffledIR").unwrap().unwrap();

    assert_eq!(shuffled.data, deflated.data);
}

/// The SOFASonix impulses with `Data.IR` written by h5py using shuffle, gzip,
/// and Fletcher32. The middle chunk skips Fletcher32 (mask 4); the last
/// chunk's four-byte checksum is at EOF.
const FLETCHER32: &[u8] = include_bytes!("data/netcdf4_fletcher32.sofa");

/// Verify odd-length compressed chunks while leaving the masked chunk untouched.
#[test]
fn fletcher32_chunks_preserve_impulses() {
    let sofa = OpenOptions::new()
        .normalized(false)
        .open_data(FLETCHER32)
        .unwrap();

    let mut impulse = [0.0; 16];
    impulse[4] = 1.0;

    assert_eq!(sofa.hrtf().data_ir.values, impulse.repeat(8 * 2));
}

/// HDF5 also accepts the legacy byte order within each 16-bit checksum sum.
#[test]
fn legacy_fletcher32_checksum_is_accepted() {
    let mut data = FLETCHER32.to_vec();
    let trailer = data.last_chunk_mut::<4>().unwrap();
    trailer.swap(0, 1);
    trailer.swap(2, 3);

    OpenOptions::new().open_data(&data).unwrap();
}

/// An intact zlib stream must not hide a corrupt checksum trailer.
#[test]
fn corrupt_fletcher32_checksum_rejects_ir() {
    let mut data = FLETCHER32.to_vec();
    *data.last_mut().unwrap() ^= 1;

    let Err(sofar::reader::Error::Parse(err)) = OpenOptions::new().open_data(&data) else {
        panic!("expected a Data.IR checksum error");
    };

    let message = err.to_string();
    assert!(
        message.contains("Data.IR") && message.contains("Fletcher32 checksum mismatch"),
        "{message}"
    );
}

/// Two measurements with big-endian `Data.IR` (f64) and `Data.Delay` (f32).
/// The sampling rate (f32) and positions (f64) are little-endian.
const MIXED_ENDIAN: &[u8] = include_bytes!("data/netcdf4_mixed_endian.sofa");

/// Big-endian doubles must be decoded before narrowing the taps to f32.
#[test]
fn big_endian_f64_preserves_taps() {
    let sofa = OpenOptions::new()
        .normalized(false)
        .open_data(MIXED_ENDIAN)
        .unwrap();

    assert_eq!(
        sofa.hrtf().data_ir.values,
        [-0.75, 0.125, 0.5, -0.25, 0.375, -0.625, -0.125, 0.875]
    );
}

/// Big-endian single-precision delays retain their fractional sample values.
#[test]
fn big_endian_f32_preserves_delays() {
    let sofa = OpenOptions::new()
        .normalized(false)
        .open_data(MIXED_ENDIAN)
        .unwrap();

    assert_eq!(sofa.hrtf().data_delay.values, [0.25, 1.5, 2.75, 0.125]);
}

/// An M × R delay matrix supplies a different stereo pair at the second measurement.
#[test]
fn measurement_delays_follow_the_selected_position() {
    let sofa = OpenOptions::new().open_data(MIXED_ENDIAN).unwrap();
    let mut filter = Filter::new(sofa.filter_len());
    sofa.filter_nointerp(0.0, 1.0, 0.0, &mut filter);

    assert_eq!(
        (filter.ldelay, filter.rdelay),
        (2.75 / 48_000.0, 0.125 / 48_000.0)
    );
}

/// A netCDF4 re-export of the SOFASonix fixture with impulses at 1 m and 2 m
/// and a single I × R delay row of [3, 7] samples at 48 kHz.
const GLOBAL_DELAY: &[u8] = include_bytes!("data/netcdf4_global_delay.sofa");

/// Doubling the reader's rate must double both the tap count and the prepared delays.
#[cfg(feature = "dsp")]
#[test]
fn renderer_plan_follows_resampled_filters() {
    use sofar::render::RendererPlan;

    let sofa = OpenOptions::new()
        .sample_rate(96_000.0)
        .normalized(false)
        .open_data(GLOBAL_DELAY)
        .unwrap();

    let mut filter = sofa.new_filter();
    sofa.filter_nointerp(1.0, 0.0, 0.0, &mut filter);

    let plan = RendererPlan::builder_for(&sofa).build().unwrap();
    let prepared = plan.filter_transform().prepare(&filter).unwrap();

    assert_eq!(prepared.filter_len(), 4);
    assert_eq!(prepared.delay_samples(), [6, 14]);
}

/// Two measurements do not turn a global stereo pair into two mono delays.
#[test]
fn global_delays_at_measured_positions() {
    let sofa = OpenOptions::new().open_data(GLOBAL_DELAY).unwrap();
    let mut filter = Filter::new(sofa.filter_len());
    let expected = (3.0 / 48_000.0, 7.0 / 48_000.0);

    sofa.filter_nointerp(1.0, 0.0, 0.0, &mut filter);
    assert_eq!((filter.ldelay, filter.rdelay), expected);

    sofa.filter_nointerp(2.0, 0.0, 0.0, &mut filter);
    assert_eq!((filter.ldelay, filter.rdelay), expected);
}

/// Whole-sample SOFA delays must survive the round trip through seconds at 48 kHz.
#[cfg(feature = "dsp")]
#[test]
fn global_delays_render_at_the_measured_samples() {
    use sofar::render::{Renderer, RendererPlan};

    let sofa = OpenOptions::new()
        .normalized(false)
        .open_data(GLOBAL_DELAY)
        .unwrap();

    let mut filter = Filter::new(sofa.filter_len());
    sofa.filter_nointerp(1.0, 0.0, 0.0, &mut filter);

    let plan = RendererPlan::builder(sofa.filter_len())
        .with_sample_rate(sofa.sample_rate())
        .with_partition_len(8)
        .build()
        .unwrap();

    let mut renderer = Renderer::builder(&plan)
        .with_max_delay(sofa.max_delay())
        .build()
        .unwrap();

    renderer.set_filter(&filter).unwrap();

    let mut input = [0.0; 8];
    input[0] = 1.0;
    let [mut left, mut right] = [[0.0; 8]; 2];

    renderer
        .process_block(&input, &mut left, &mut right)
        .unwrap();

    assert_eq!(left.iter().position(|s| s.abs() > 0.5), Some(3));
    assert_eq!(right.iter().position(|s| s.abs() > 0.5), Some(7));
}

/// Interpolation blends the two impulses but leaves each ear's global delay unchanged.
#[test]
fn global_delays_between_measurements() {
    let sofa = OpenOptions::new()
        .normalized(false)
        .open_data(GLOBAL_DELAY)
        .unwrap();
    let mut filter = Filter::new(sofa.filter_len());
    sofa.filter(1.5, 0.0, 0.0, &mut filter);

    assert_eq!(filter.left.as_ref(), [0.5, 0.5]);
    assert_eq!(
        (filter.ldelay, filter.rdelay),
        (3.0 / 48_000.0, 7.0 / 48_000.0)
    );
}

/// One shuffled, deflated chunk per measurement. HDF5's chunk B-tree K was
/// set to 4, so the 96 chunks span 16 leaves below two internal levels.
#[test]
fn multilevel_chunk_index_preserves_all_measurements() {
    let sofa = OpenOptions::new()
        .normalized(false)
        .open_data(include_bytes!("data/netcdf4_multilevel_chunks.sofa"))
        .unwrap();

    let expected: Vec<_> = (1..=96)
        .flat_map(|i| {
            let tap = i as f32 / 128.0;
            [tap, 0.0, 0.0, -tap]
        })
        .collect();

    assert_eq!(sofa.hrtf().data_ir.values, expected);
}
