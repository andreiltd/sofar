use std::fmt;
use std::sync::Arc;

use realfft::num_complex::Complex;

use crate::filter::Filter;

use super::{DelayMode, Error, RendererOptions, RendererPlan};

/// Reason a prepared filter cannot be used with a renderer's FFT layout.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PreparedFilterMismatch {
    /// The filter has a different tap count per ear.
    #[error("filter length differs (filter: {filter}, renderer: {renderer})")]
    FilterLength {
        /// Prepared filter's tap count per ear.
        filter: usize,
        /// Renderer's required tap count per ear.
        renderer: usize,
    },
    /// The filter was partitioned for a different partition length.
    #[error("partition length differs (filter: {filter}, renderer: {renderer})")]
    PartitionLength {
        /// Partition length used for preparation, in samples.
        filter: usize,
        /// Renderer's partition length, in samples.
        renderer: usize,
    },
    /// The filter's delays were converted at a different sample rate.
    #[error("sample rate differs (filter: {filter}, renderer: {renderer})")]
    SampleRate {
        /// Preparation sample rate, in hertz.
        filter: f32,
        /// Renderer's sample rate, in hertz.
        renderer: f32,
    },
}

/// Filter dimensions and sample rate that must match the renderer's layout.
#[derive(Clone, Copy, Debug)]
pub(super) struct FilterLayout {
    /// Sample rate in hertz, also used to convert filter delays.
    pub sample_rate: f32,
    /// FIR tap count per ear before partitioning.
    pub filter_len: usize,
    /// Samples processed per convolution partition.
    pub partition_len: usize,
}

impl FilterLayout {
    /// Check that a filter prepared with layout `other` fits this renderer layout.
    pub fn validate(self, other: Self) -> Result<(), Error> {
        let mismatch = if self.filter_len != other.filter_len {
            PreparedFilterMismatch::FilterLength {
                filter: other.filter_len,
                renderer: self.filter_len,
            }
        } else if self.partition_len != other.partition_len {
            PreparedFilterMismatch::PartitionLength {
                filter: other.partition_len,
                renderer: self.partition_len,
            }
        } else if self.sample_rate.to_bits() != other.sample_rate.to_bits() {
            PreparedFilterMismatch::SampleRate {
                filter: other.sample_rate,
                renderer: self.sample_rate,
            }
        } else {
            return Ok(());
        };

        Err(Error::IncompatiblePreparedFilter { mismatch })
    }
}

/// An immutable stereo filter prepared for a particular FFT layout.
///
/// Cloning shares the spectra and is inexpensive. Destroy the last owner on a
/// non-real-time thread. The same filter can be used by independently created
/// plans with matching sample rate, filter length, and partition length.
#[derive(Clone)]
pub struct PreparedFilter(
    /// Shared owner of both ears' immutable spectra and delay metadata.
    pub(super) Arc<PreparedFilterData>,
);

/// Immutable stereo spectra, layout, and delays shared by prepared-filter handles.
pub(super) struct PreparedFilterData {
    /// Preparation layout required by compatible renderers.
    pub layout: FilterLayout,
    /// Left/right spectra, each flattened as partition-major FFT bins.
    pub spectra: [Box<[Complex<f32>]>; 2],
    /// Left/right delays in whole samples, converted from seconds.
    pub delays: [usize; 2],
}

impl PreparedFilter {
    /// Original FIR length in samples.
    pub fn filter_len(&self) -> usize {
        self.0.layout.filter_len
    }

    /// Partition length used to prepare the filter.
    pub fn partition_len(&self) -> usize {
        self.0.layout.partition_len
    }

    /// Sample rate used to convert delay values to samples.
    pub fn sample_rate(&self) -> f32 {
        self.0.layout.sample_rate
    }

    /// Left and right delays in samples. Whole-sample delays survive conversion
    /// to seconds and back. Fractional delays round toward zero.
    pub fn delay_samples(&self) -> [usize; 2] {
        self.0.delays
    }
}

impl fmt::Debug for PreparedFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedFilter")
            .field("filter_len", &self.filter_len())
            .field("partition_len", &self.partition_len())
            .field("sample_rate", &self.sample_rate())
            .field("delay_samples", &self.delay_samples())
            .finish_non_exhaustive()
    }
}

/// Reusable FFT workspace for preparing filters outside the audio callback.
///
/// [`Self::prepare`] reuses scratch buffers but allocates the returned
/// filter's immutable stereo spectra. Construction and cloning allocate scratch.
/// Use [`FilterPublisher::prepare_with`](super::FilterPublisher::prepare_with)
/// to reuse storage returned by a particular renderer.
#[derive(Clone)]
pub struct FilterTransform {
    /// Shared layout and FFT plans used for preparation.
    pub(super) plan: RendererPlan,
    /// Workspace for one zero-padded time-domain partition (`fft_len` samples).
    input: Box<[f32]>,
    /// Reusable forward-FFT workspace sized for the plan.
    scratch: Vec<Complex<f32>>,
}

impl FilterTransform {
    pub(super) fn new(plan: RendererPlan) -> Self {
        Self {
            input: vec![0.0; plan.0.fft_len].into_boxed_slice(),
            scratch: plan.0.rfft.make_scratch_vec(),
            plan,
        }
    }

    /// Transform a time-domain filter after validating both ears.
    ///
    /// Each ear must have the plan's tap count. NaN or infinite coefficients
    /// return [`Error::NonFiniteFilterTap`]. Delays must be finite, nonnegative,
    /// and representable in samples. Their maximum is a renderer option.
    pub fn prepare(&mut self, filter: &Filter) -> Result<PreparedFilter, Error> {
        let delays = self.plan.validate_time_domain_filter(filter, None)?;

        self.prepare_validated(filter, delays, None)
    }

    /// Transform validated taps and delays, reusing unshared storage of the same layout.
    pub(crate) fn prepare_validated(
        &mut self,
        filter: &Filter,
        delays: [usize; 2],
        storage: Option<PreparedFilter>,
    ) -> Result<PreparedFilter, Error> {
        let mut prepared = storage.unwrap_or_else(|| self.plan.allocate_filter());

        self.plan.transform_filter(
            filter,
            delays,
            &mut prepared,
            &mut self.input,
            &mut self.scratch,
        )?;

        Ok(prepared)
    }
}

impl fmt::Debug for FilterTransform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FilterTransform")
            .field("plan", &self.plan)
            .finish_non_exhaustive()
    }
}

impl RendererPlan {
    /// Validate both tap buffers and return their delays in whole samples.
    ///
    /// Standalone preparation retains delays for use by any compatible renderer.
    /// A bound renderer ignores them entirely or enforces its configured limit.
    pub(super) fn validate_time_domain_filter(
        &self,
        filter: &Filter,
        options: Option<RendererOptions>,
    ) -> Result<[usize; 2], Error> {
        let channels = [&filter.left, &filter.right];

        for taps in channels {
            if taps.len() != self.filter_len() {
                return Err(Error::InvalidFilterLength {
                    actual: taps.len(),
                    expected: self.filter_len(),
                });
            }
        }

        let delays = match options {
            Some(options) if options.delays == DelayMode::Disabled => [0; 2],
            _ => [
                delay_samples(filter.ldelay, self.sample_rate())?,
                delay_samples(filter.rdelay, self.sample_rate())?,
            ],
        };

        for taps in channels {
            if let Some(index) = taps.iter().position(|tap| !tap.is_finite()) {
                return Err(Error::NonFiniteFilterTap { index });
            }
        }

        if let Some(options) = options {
            options.validate_delays(delays)?;
        }

        Ok(delays)
    }

    /// Allocate silent, unshared filter storage for this plan's layout.
    pub(super) fn allocate_filter(&self) -> PreparedFilter {
        let spectra = std::array::from_fn(|_| {
            vec![Complex::new(0.0, 0.0); self.0.spectra_data_len].into_boxed_slice()
        });

        PreparedFilter(Arc::new(PreparedFilterData {
            layout: self.0.layout,
            spectra,
            delays: [0; 2],
        }))
    }

    /// Overwrite unshared filter storage with the spectra of `filter`.
    ///
    /// `delays` must come from [`Self::validate_time_domain_filter`] for the
    /// same filter, and `output` must have this plan's layout. `input` and
    /// `scratch` are forward-FFT workspaces sized for this plan.
    ///
    /// 1. Record the validated delays in `output`.
    /// 2. For each ear, copy every FIR partition into the zero-padded FFT
    ///    input and transform it into that partition's spectrum. The forward
    ///    FFT writes every bin, so stale spectra need no clearing.
    ///
    /// # Panics
    ///
    /// Panics if `output` is shared with another handle.
    pub(super) fn transform_filter(
        &self,
        filter: &Filter,
        delays: [usize; 2],
        output: &mut PreparedFilter,
        input: &mut [f32],
        scratch: &mut [Complex<f32>],
    ) -> Result<(), Error> {
        let data = Arc::get_mut(&mut output.0).expect("filter storage is unshared");

        debug_assert!(
            data.spectra
                .iter()
                .all(|s| s.len() == self.0.spectra_data_len)
        );

        data.layout = self.0.layout;
        data.delays = delays;

        for (taps, spectra) in [&filter.left, &filter.right]
            .into_iter()
            .zip(&mut data.spectra)
        {
            for (partition, spectrum) in taps
                .chunks(self.partition_len())
                .zip(spectra.chunks_exact_mut(self.0.spectra_len))
            {
                input[..partition.len()].copy_from_slice(partition);

                // Zero the FFT tail, including any unused taps in the last partition.
                input[partition.len()..].fill(0.0);
                self.0.rfft.process_with_scratch(input, spectrum, scratch)?;
            }
        }

        Ok(())
    }
}

/// Preserve whole-sample delays and truncate fractional ones toward zero.
fn delay_samples(delay_seconds: f32, sample_rate: f32) -> Result<usize, Error> {
    let samples = delay_seconds * sample_rate;

    if delay_seconds < 0.0 || !samples.is_finite() || samples >= usize::MAX as f32 {
        return Err(Error::InvalidDelay { delay_seconds });
    }

    // Multiplying back can undershoot by one ULP. Recover the next sample
    // only if the reader would encode it as exactly these f32 seconds.
    let upper = samples.ceil();

    if samples < upper && upper / sample_rate == delay_seconds {
        return Ok(upper as usize);
    }

    Ok(samples as usize)
}

/// Convert a maximum delay to whole samples, rounding up.
///
/// The ceiling covers both truncated fractional delays and whole samples
/// recovered by [`delay_samples`].
pub(super) fn delay_capacity(delay_seconds: f32, sample_rate: f32) -> Result<usize, Error> {
    let samples = (delay_seconds * sample_rate).ceil();

    if delay_seconds < 0.0 || !samples.is_finite() || samples >= usize::MAX as f32 {
        return Err(Error::InvalidDelay { delay_seconds });
    }

    Ok(samples as usize)
}
