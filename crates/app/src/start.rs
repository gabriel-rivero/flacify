//! When a streaming playback may start: the rule both front ends share.
//!
//! The product is the generated band, so a track whose render has not produced the
//! prebuffer yet waits rather than starting on the original. The `egui` window
//! (`ui.rs`) and the app shell (`crates/desktop`) both call [`should_start`]: one rule,
//! so the two cannot disagree about when the first note plays.

/// Seconds of generated audio the frontier must hold ahead of the playhead before the
/// first sample plays, so the start is the generated band and not a fallback.
pub const PREBUFFER_SECS: usize = 2;

/// How long a loaded renderer may take to reach the prebuffer before playback starts on
/// the original anyway. It applies only once the model has finished loading: a cold load
/// is not slowness, and waiting on it is what the product promises.
pub const START_BUDGET_SECS: f64 = 30.0;

/// The prebuffer in frames for a device at this rate.
pub fn prebuffer_frames(device_rate: u32) -> usize {
    (device_rate as usize).saturating_mul(PREBUFFER_SECS)
}

/// Whether playback may begin, given what exists and whether the model is still loading.
pub fn should_start(
    ready_frames: usize,
    prebuffer_frames: usize,
    has_frontier: bool,
    model_loading: bool,
    elapsed_secs: f64,
) -> bool {
    // Nothing to generate (a full-band file, a cache hit) starts at once.
    !has_frontier
        // The product: the generated band exists for the first note.
        || ready_frames >= prebuffer_frames
        // Only a renderer that is loaded and still behind is "slow". Loading is not slow;
        // it is not ready, and waiting out a 24 s weight load is what was promised.
        || (elapsed_secs > START_BUDGET_SECS && !model_loading)
}

/// Whether the model is still coming up for this track.
///
/// A frontier is only present when this track has to render, and the model loads lazily on
/// that path, so "no device yet" and "still loading" are the same state. A render that has
/// already stopped (a failure ends it too) will never load the model, so it is not a load in
/// progress: treating it as one would make the wait forever instead of starting on the
/// original and saying why.
pub fn model_is_loading(has_frontier: bool, loaded: bool, render_stopped: bool) -> bool {
    has_frontier && !loaded && !render_stopped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn given_a_loading_model_past_the_budget_when_the_start_is_decided_then_it_keeps_waiting() {
        // The reported bug: "generating stuck at 0, no GPU, no blue waveform, yet playback
        // started". A cold load measured 23.9 s on this box (16.9 s weights + 2.5 s warmup
        // + the first window), so a 30 s wall-clock timer fired while the weights were still
        // loading. Loading is not slowness: the window must wait, however long it takes.
        assert!(
            !should_start(0, 96_000, true, true, 31.0),
            "a model still loading must not start playback on the original"
        );
        assert!(
            !should_start(0, 96_000, true, true, 5_000.0),
            "there is no timeout on being not ready yet"
        );
    }

    #[test]
    fn given_a_loaded_renderer_behind_the_budget_when_deciding_then_it_starts_on_the_original() {
        // The case the budget exists for: a CPU box at RTF 7.7 will never fill the
        // prebuffer, and silence would be worse than the original.
        assert!(should_start(0, 96_000, true, false, 31.0));
        assert!(
            !should_start(0, 96_000, true, false, 10.0),
            "inside the budget it keeps waiting for the generated band"
        );
    }

    #[test]
    fn given_a_frontier_at_the_prebuffer_when_deciding_then_it_starts_already_enhanced() {
        // The normal path, and the one the product promises: the first note is generated.
        assert!(should_start(96_000, 96_000, true, true, 0.0));
        assert!(should_start(120_000, 96_000, true, true, 0.0));
    }

    #[test]
    fn given_no_frontier_when_deciding_then_it_starts_at_once() {
        // A full-band file or a cache hit has nothing to generate, so there is nothing to
        // wait for and no model is loading.
        assert!(should_start(0, 96_000, false, false, 0.0));
    }

    #[test]
    fn given_a_finished_render_when_deciding_to_start_then_it_is_not_treated_as_still_loading() {
        // A render that has already stopped (a failure ends it too) will never load the
        // model, so it must not read as "still loading"; the budget then starts on the
        // original instead of waiting out a load that is never coming.
        assert!(!model_is_loading(true, false, true));
        assert!(should_start(
            0,
            96_000,
            true,
            model_is_loading(true, false, true),
            31.0
        ));
        // Still a load while it is genuinely loading.
        assert!(model_is_loading(true, false, false));
        // Nothing to generate: never a load.
        assert!(!model_is_loading(false, false, false));
    }

    #[test]
    fn given_a_device_rate_when_the_prebuffer_is_asked_for_then_it_is_two_seconds() {
        assert_eq!(prebuffer_frames(48_000), 96_000);
        assert_eq!(prebuffer_frames(44_100), 88_200);
    }
}
