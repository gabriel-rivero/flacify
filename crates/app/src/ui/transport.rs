//! The bottom bar: what is playing, the standard transport, and the A/B switch.
//!
//! This is the part that makes it a player rather than a spectrum analyser with playback
//! buttons. Prev / play-pause / next, a draggable seek bar with elapsed and total, volume
//! with mute, shuffle and repeat, and the product's A/B switch kept as its own control
//! (ADR-017: the switch names the side it plays and never carries renderer status).

use std::sync::Arc;

use eframe::egui;

use crate::player::Controls;
use crate::playlist::Repeat;

use super::theme;

/// What the bar asked for, so the app applies it after the frame (it may reload the track).
#[derive(Default)]
pub struct Response {
    pub play_pause: bool,
    pub previous: bool,
    pub next: bool,
    /// A seek to this fraction of the track, when the bar was dragged or clicked.
    pub seek_fraction: Option<f32>,
    pub toggle_switch: bool,
    pub shuffle: Option<bool>,
    pub repeat: Option<Repeat>,
    /// A new volume from the slider.
    pub volume: Option<f32>,
    pub mute: Option<bool>,
    pub toggle_details: bool,
}

/// The parts of the bar's state it does not own.
pub struct Bar<'a> {
    pub controls: &'a Arc<Controls>,
    pub sample_rate: u32,
    /// Title and artist for the now-playing block.
    pub title: &'a str,
    pub artist: Option<&'a str>,
    /// The switch's caption, already decided by the app (never a status message).
    pub switch_label: &'a str,
    /// Whether the switch may be used.
    pub switch_enabled: bool,
    pub shuffle: bool,
    pub repeat: Repeat,
    pub details_open: bool,
    /// Whether the current track has a known length (a live stream does not).
    pub seekable: bool,
}

/// Draw the bar and return what the user asked for.
pub fn show(ui: &mut egui::Ui, bar: &Bar<'_>) -> Response {
    let mut response = Response::default();

    ui.horizontal(|ui| {
        // Now playing: title over artist, left-aligned.
        ui.vertical(|ui| {
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new(clip(bar.title, 260.0))
                    .size(15.0)
                    .strong()
                    .color(theme::TEXT),
            );
            if let Some(artist) = bar.artist.filter(|text| !text.is_empty()) {
                ui.label(
                    egui::RichText::new(clip(artist, 260.0))
                        .size(theme::caption_size())
                        .color(theme::TEXT_WEAK),
                );
            }
        });
        ui.add_space(theme::GAP);

        // The centre column: transport, then the seek line.
        ui.vertical(|ui| {
            ui.horizontal(|ui| {
                if ui.button("Prev").on_hover_text("previous").clicked() {
                    response.previous = true;
                }
                let playing = bar.controls.is_playing();
                let glyph = if playing { "Pause" } else { "Play" };
                if ui
                    .add(egui::Button::new(egui::RichText::new(glyph).size(15.0)))
                    .on_hover_text(if playing { "pause" } else { "play" })
                    .clicked()
                {
                    response.play_pause = true;
                }
                if ui.button("Next").on_hover_text("next").clicked() {
                    response.next = true;
                }

                ui.add_space(theme::GAP_SMALL);
                // The A/B switch: its own control in the switch's accent.
                let switch = egui::Button::new(egui::RichText::new(bar.switch_label).color(
                    if bar.switch_enabled {
                        theme::SWITCH
                    } else {
                        theme::TEXT_WEAK
                    },
                ))
                .fill(theme::CARD);
                if ui.add_enabled(bar.switch_enabled, switch).clicked() {
                    response.toggle_switch = true;
                }
            });
            if bar.seekable {
                response.seek_fraction = seek_line(ui, bar.controls, bar.sample_rate);
            }
        });

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add_space(6.0);
            // Details drawer toggle, on the far right.
            if ui
                .selectable_label(bar.details_open, "Details")
                .on_hover_text("waveform, spectrum and render status")
                .clicked()
            {
                response.toggle_details = true;
            }
            ui.add_space(theme::GAP);

            // Shuffle and repeat.
            let shuffle_on = bar.shuffle;
            if ui
                .selectable_label(shuffle_on, "Shuffle")
                .on_hover_text("shuffle")
                .clicked()
            {
                response.shuffle = Some(!shuffle_on);
            }
            let repeat_label = match bar.repeat {
                Repeat::Off => "Repeat off",
                Repeat::All => "Repeat all",
                Repeat::One => "Repeat one",
            };
            if ui
                .selectable_label(bar.repeat != Repeat::Off, repeat_label)
                .on_hover_text("repeat")
                .clicked()
            {
                response.repeat = Some(bar.repeat.next());
            }

            ui.add_space(theme::GAP);
            // Volume: mute, then a slider, right to left so the slider grows leftward.
            let muted = bar.controls.is_muted();
            if ui
                .selectable_label(muted, if muted { "Muted" } else { "Mute" })
                .on_hover_text("mute")
                .clicked()
            {
                response.mute = Some(!muted);
            }
            let mut volume = if muted { 0.0 } else { bar.controls.volume() };
            if ui
                .add(
                    egui::Slider::new(&mut volume, 0.0..=1.0)
                        .show_value(false)
                        .trailing_fill(true),
                )
                .dragged()
                || (ui.input(|input| input.pointer.any_released())
                    && ui.rect_contains_pointer(ui.min_rect()))
            {
                response.volume = Some(volume);
            }
        });
    });

    response
}

/// The seek bar: elapsed, a draggable fill, total. Returns a fraction when it moved.
fn seek_line(ui: &mut egui::Ui, controls: &Controls, rate: u32) -> Option<f32> {
    let mut seek = None;
    let total = controls.frames.max(1);
    let position = controls.position_frames().min(total);
    let elapsed = position as f64 / f64::from(rate.max(1));
    let duration = total as f64 / f64::from(rate.max(1));

    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(format_time(elapsed))
                .size(theme::caption_size())
                .color(theme::TEXT_WEAK),
        );
        let width = (ui.available_width() - 60.0).max(60.0);
        let (rect, response) =
            ui.allocate_exact_size(egui::vec2(width, 16.0), egui::Sense::click_and_drag());
        let track = egui::Rect::from_center_size(rect.center(), egui::vec2(rect.width(), 4.0));
        let painter = ui.painter();
        painter.rect_filled(track, egui::Rounding::same(2.0), theme::LINE);
        let fraction = (position as f32 / total as f32).clamp(0.0, 1.0);
        let filled =
            egui::Rect::from_min_size(track.min, egui::vec2(track.width() * fraction, 4.0));
        painter.rect_filled(filled, egui::Rounding::same(2.0), theme::ACCENT);
        let knob = egui::pos2(track.left() + track.width() * fraction, track.center().y);
        painter.circle_filled(knob, 5.0, theme::TEXT);

        if response.clicked() || response.dragged() {
            if let Some(pointer) = response.interact_pointer_pos() {
                let moved = ((pointer.x - track.left()) / track.width()).clamp(0.0, 1.0);
                seek = Some(moved);
            }
        }
        ui.label(
            egui::RichText::new(format_time(duration))
                .size(theme::caption_size())
                .color(theme::TEXT_WEAK),
        );
    });
    seek
}

/// `m:ss`, or `h:mm:ss` past an hour.
pub fn format_time(seconds: f64) -> String {
    let total = seconds.max(0.0) as u64;
    let (hours, minutes, secs) = (total / 3600, (total % 3600) / 60, total % 60);
    if hours > 0 {
        format!("{hours}:{minutes:02}:{secs:02}")
    } else {
        format!("{minutes}:{secs:02}")
    }
}

fn clip(text: &str, max_width: f32) -> String {
    let per_char = 15.0 * 0.55;
    let max = (max_width / per_char).max(1.0) as usize;
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max.saturating_sub(1)).collect();
    out.push('.');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn given_seconds_when_formatted_then_hours_appear_only_when_earned() {
        assert_eq!(format_time(0.0), "0:00");
        assert_eq!(format_time(59.9), "0:59");
        assert_eq!(format_time(125.0), "2:05");
        assert_eq!(format_time(3725.0), "1:02:05");
        assert_eq!(format_time(-3.0), "0:00");
    }

    #[test]
    fn given_a_long_title_when_clipped_then_it_ends_in_an_ellipsis() {
        assert!(clip(&"x".repeat(80), 100.0).ends_with('.'));
        assert_eq!(clip("short", 100.0), "short");
    }
}
