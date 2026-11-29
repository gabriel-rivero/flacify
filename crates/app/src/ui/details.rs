//! The details drawer: the render diagnostics and the two pictures, reused as they were.
//!
//! The waveform, spectrum, render status, metadata and the warning lines were the whole
//! window before the shell existed. They are not wrong; they were just dominating. Here they
//! are assembled from the parent module's own drawing methods, so the drawer opens over the
//! same code with the same wording and nothing is re-implemented beside it. The drawer is what
//! `▴ Details` opens, and it is where a listener looks when the A/B switch cannot be used yet.

use eframe::egui;

use super::PlayerApp;

/// Draw the drawer's contents: the two pictures, then the status lines.
///
/// `prepared_frames` is read once per frame by the caller and passed in, so the waveform and
/// the render status cannot disagree about this frame's frontier.
pub fn show(app: &mut PlayerApp, ui: &mut egui::Ui, prepared_frames: usize) {
    app.draw_spectrum(ui);
    app.draw_waveform(ui);
    app.draw_progress(ui);
    app.draw_render_status(ui, prepared_frames);
    app.draw_metadata(ui);
    app.draw_disclaimer(ui);
    app.draw_live(ui);
    app.draw_sink(ui);
    app.draw_stream_errors(ui);
    app.draw_cpu_warning(ui);
    app.draw_error(ui);
}
