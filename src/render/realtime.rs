use std::fmt;
use std::ptr;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicPtr, Ordering},
};

use ringbuf::{
    HeapCons, HeapProd, HeapRb,
    traits::{Consumer, Observer, Producer, Split},
};

use crate::filter::Filter;

use super::convolution::Engine;
use super::filter::PreparedFilterData;
use super::{
    Error, FilterTransform, FilterUpdateError, OutputMode, PreparedFilter, Renderer,
    RendererOptions, RendererPlan,
};

/// Filters the renderer can return before the publisher must reclaim them.
const RETURN_CAPACITY: usize = 8;

/// Worker-side endpoint that updates one [`RealtimeRenderer`].
///
/// Create both endpoints with [`Renderer::into_realtime`]. Publishing hands a
/// filter to the renderer, which adopts it at its next partition boundary.
/// Displaced filters return to this endpoint, which keeps at most one unshared
/// filter for reuse and frees the rest off the audio thread.
///
/// Updates are latest-wins: publishing replaces an update the renderer has not
/// adopted yet. An ongoing crossfade finishes before the latest update starts.
///
/// Use this endpoint outside the audio callback. Dropping it is safe at any
/// time; the renderer keeps rendering its current filters and frees returned
/// filters when it is dropped.
pub struct FilterPublisher {
    /// Shared plan used to validate prepared filters.
    plan: RendererPlan,
    /// Reusable FFT workspace needed only for time-domain filters.
    transform: Option<FilterTransform>,
    /// Bound renderer's policies, including its delay-capacity limit.
    options: RendererOptions,
    /// Latest-update slot; replaced owners are reclaimed by the publisher.
    mailbox: Arc<Mailbox>,
    /// Retired-owner queue consumer, drained off the audio thread.
    returned: HeapCons<PreparedFilter>,
    /// Unshared spectra from a retired or superseded update.
    spare: Option<PreparedFilter>,
}

impl FilterPublisher {
    /// Prepare a filter for this renderer without publishing it.
    ///
    /// Share one FFT workspace across compatible publishers and stage all
    /// updates before calling [`Self::publish`] on each. Preparation leaves
    /// the pending update untouched and never creates a publisher workspace.
    /// It reuses unshared filter storage when available, allocating otherwise.
    ///
    /// The result stores zero delays if the renderer ignores delays. Use
    /// [`FilterTransform::prepare`] instead to retain delays for other renderers.
    ///
    /// # Errors
    ///
    /// Fails if the renderer is disconnected, the transform's layout does not
    /// match, the taps are invalid, or enabled delays are invalid or too long.
    pub fn prepare_with(
        &mut self,
        transform: &mut FilterTransform,
        filter: &Filter,
    ) -> Result<PreparedFilter, Error> {
        self.prepare(filter, Some(transform))
    }

    /// Prepare a time-domain filter and publish it to the renderer.
    ///
    /// The first call on a connected publisher allocates its FFT workspace.
    /// As with [`Self::prepare_with`], this reuses available filter storage
    /// and ignores delay metadata if delays are disabled. Nothing is published
    /// on error.
    ///
    /// # Errors
    ///
    /// - [`Error::RendererDisconnected`] if the renderer has been dropped. The
    ///   filter is not prepared.
    /// - The errors of [`FilterTransform::prepare`] for invalid taps or enabled delays.
    /// - [`Error::DelayExceedsCapacity`] if a delay exceeds the renderer's
    ///   maximum delay.
    pub fn publish_filter(&mut self, filter: &Filter) -> Result<(), Error> {
        let prepared = self.prepare(filter, None)?;

        self.publish(prepared).map_err(|error| error.reason)
    }

    /// Use the caller's compatible workspace or lazily allocate our own.
    fn prepare(
        &mut self,
        filter: &Filter,
        transform: Option<&mut FilterTransform>,
    ) -> Result<PreparedFilter, Error> {
        self.begin_update()?;

        let transform = match transform {
            Some(transform) => {
                self.plan.0.layout.validate(transform.plan.0.layout)?;
                transform
            }
            None => self
                .transform
                .get_or_insert_with(|| self.plan.filter_transform()),
        };

        let delays = self
            .plan
            .validate_time_domain_filter(filter, Some(self.options))?;

        transform.prepare_validated(filter, delays, self.spare.take())
    }

    /// Validate and publish a filter that is already prepared, for example
    /// one cached or prepared by a separate [`FilterTransform`].
    ///
    /// This reclaims returned filters without allocating an FFT workspace.
    /// Invalid updates retain ownership in the error and leave the existing
    /// pending update unchanged.
    pub fn publish(&mut self, filter: PreparedFilter) -> Result<(), FilterUpdateError> {
        let validation = self
            .begin_update()
            .and_then(|()| self.options.validate_filter(&self.plan, &filter));

        if let Err(reason) = validation {
            return Err(FilterUpdateError { reason, filter });
        }

        if let Some(superseded) = self.mailbox.replace(Some(filter)) {
            self.recycle(superseded);
        }

        Ok(())
    }

    /// Drain returned filters before preparing or publishing an update.
    fn begin_update(&mut self) -> Result<(), Error> {
        if !self.is_connected() {
            self.reclaim();
            return Err(Error::RendererDisconnected);
        }

        while let Some(filter) = self.returned.try_pop() {
            self.recycle(filter);
        }

        Ok(())
    }

    /// Keep one reusable owner without retaining filters shared with a cache.
    fn recycle(&mut self, mut filter: PreparedFilter) {
        if self.spare.is_none() && Arc::get_mut(&mut filter.0).is_some() {
            self.spare = Some(filter);
        }
    }

    /// Free the spare and all returned filters on this non-real-time thread.
    ///
    /// Preparation and publication already drain the return queue. Call this
    /// when idle to release the storage they retain for the next update.
    pub fn reclaim(&mut self) {
        self.spare = None;

        while self.returned.try_pop().is_some() {}
    }

    /// Whether the bound [`RealtimeRenderer`] still exists.
    ///
    /// Once this returns `false`, publishing fails with
    /// [`Error::RendererDisconnected`].
    pub fn is_connected(&self) -> bool {
        self.mailbox.connected.load(Ordering::Acquire)
    }
}

impl fmt::Debug for FilterPublisher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FilterPublisher")
            .field("plan", &self.plan)
            .field("connected", &self.is_connected())
            .finish_non_exhaustive()
    }
}

/// Renderer that adopts filters from its bound [`FilterPublisher`].
///
/// Create both endpoints with [`Renderer::into_realtime`]. Processing adopts
/// the latest published filter at partition boundaries and sends displaced
/// filters back to the publisher. It never allocates or frees memory,
/// including its first call on a fresh thread. If returned filters have not
/// been reclaimed yet, adoption is deferred without interrupting rendering.
///
/// This type intentionally does not expose mutable access to the underlying
/// renderer. Drop it outside the audio callback, after stopping audio processing.
pub struct RealtimeRenderer {
    /// Per-source DSP state with preallocated processing buffers.
    renderer: Renderer,
    /// Bound mailbox consumer and retirement-queue producer.
    updates: RtUpdates,
}

impl RealtimeRenderer {
    /// Bind `renderer` to a new publisher.
    pub(super) fn new(renderer: Renderer) -> (FilterPublisher, Self) {
        Self::with_return_capacity(renderer, RETURN_CAPACITY)
    }

    /// Bind `renderer` to a new publisher that can hold `return_capacity`
    /// returned filters.
    ///
    /// Drop spare and retired filters before binding the endpoints so the
    /// audio thread never has to return them.
    fn with_return_capacity(
        mut renderer: Renderer,
        return_capacity: usize,
    ) -> (FilterPublisher, Self) {
        assert!(return_capacity > 0);

        renderer.engine.release_unused();

        let mailbox = Arc::new(Mailbox {
            pending: AtomicPtr::new(ptr::null_mut()),
            connected: AtomicBool::new(true),
        });
        let (returned, returns) = HeapRb::new(return_capacity).split();

        let publisher = FilterPublisher {
            plan: renderer.plan().clone(),
            transform: None,
            options: renderer.options(),
            mailbox: Arc::clone(&mailbox),
            returned: returns,
            spare: None,
        };

        let renderer = Self {
            renderer,
            updates: RtUpdates { mailbox, returned },
        };

        (publisher, renderer)
    }

    /// Shared configuration and FFT plans.
    pub fn plan(&self) -> &RendererPlan {
        self.renderer.plan()
    }

    /// Apply pending updates and render mono input into stereo output.
    ///
    /// Length requirements and panics are the same as [`Renderer::process_block`].
    pub fn process_block(
        &mut self,
        input: &[f32],
        left: &mut [f32],
        right: &mut [f32],
    ) -> Result<(), Error> {
        self.process(input, left, right, OutputMode::Overwrite)
    }

    /// Apply pending updates and accumulate rendered samples into a stereo bus.
    ///
    /// Length requirements and panics are the same as [`Renderer::process_block`].
    pub fn process_block_add(
        &mut self,
        input: &[f32],
        left: &mut [f32],
        right: &mut [f32],
    ) -> Result<(), Error> {
        self.process(input, left, right, OutputMode::Add)
    }

    /// Clear processing history without discarding filters or pending updates.
    ///
    /// An active transition restarts as described by [`Renderer::reset`].
    pub fn reset(&mut self) {
        self.renderer.reset();
    }

    /// Render with updates applied at partition boundaries, then return
    /// filters retired by the final partition.
    fn process(
        &mut self,
        input: &[f32],
        left: &mut [f32],
        right: &mut [f32],
        mode: OutputMode,
    ) -> Result<(), Error> {
        let updates = &mut self.updates;
        let result = self
            .renderer
            .process(input, left, right, mode, |engine| updates.apply(engine));

        // Return final-partition owners while space remains, even without another callback.
        updates.return_retired(&mut self.renderer.engine);

        result
    }
}

impl fmt::Debug for RealtimeRenderer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RealtimeRenderer")
            .field("renderer", &self.renderer)
            .finish_non_exhaustive()
    }
}

impl Drop for RealtimeRenderer {
    fn drop(&mut self) {
        self.updates
            .mailbox
            .connected
            .store(false, Ordering::Release);
    }
}

/// Audio-thread endpoint for adopting filters and returning retired owners.
struct RtUpdates {
    /// Latest published owner, taken only when return capacity is available.
    mailbox: Arc<Mailbox>,
    /// Queue producer transferring retired owners back to the worker.
    returned: HeapProd<PreparedFilter>,
}

impl RtUpdates {
    /// Return retired owners before reserving space to adopt a pending filter.
    fn apply(&mut self, engine: &mut Engine) {
        self.return_retired(engine);

        // Leave the pending owner in the mailbox unless a displaced owner can be returned.
        if self.returned.is_full() {
            return;
        }

        let Some(filter) = self.mailbox.replace(None) else {
            return;
        };

        let Some(retired) = engine.install(filter) else {
            return;
        };

        self.returned
            .try_push(retired)
            .expect("retirement capacity was reserved before taking the update");
    }

    fn return_retired(&mut self, engine: &mut Engine) {
        while !self.returned.is_full() {
            let Some(filter) = engine.take_retired() else {
                break;
            };

            self.returned
                .try_push(filter)
                .expect("retirement capacity was checked");
        }
    }
}

/// Single-slot, latest-wins transfer of a prepared filter's owning `Arc`.
///
/// Each non-null pointer owns one strong reference, transferred only by swapping.
/// Readers never dereference a borrowed pointer.
struct Mailbox {
    /// Null when empty; otherwise owns one `Arc<PreparedFilterData>` reference.
    pending: AtomicPtr<PreparedFilterData>,
    /// Cleared when the bound real-time renderer begins dropping.
    connected: AtomicBool,
}

impl Mailbox {
    /// Transfer the incoming owner's strong reference into the slot and take the old one.
    fn replace(&self, filter: Option<PreparedFilter>) -> Option<PreparedFilter> {
        // Only the swap transfers ownership. A publication racing an empty
        // check stays pending for the next partition.
        if filter.is_none() && self.pending.load(Ordering::Relaxed).is_null() {
            return None;
        }

        let new = filter.map_or(ptr::null_mut(), |filter| Arc::into_raw(filter.0).cast_mut());
        let old = self.pending.swap(new, Ordering::AcqRel);

        if old.is_null() {
            return None;
        }

        // SAFETY: swap transferred the slot's unique strong reference to
        // this caller. Every stored pointer came from Arc::into_raw above.
        Some(PreparedFilter(unsafe { Arc::from_raw(old) }))
    }
}

impl Drop for Mailbox {
    fn drop(&mut self) {
        drop(self.replace(None));
    }
}

#[cfg(test)]
mod tests;
