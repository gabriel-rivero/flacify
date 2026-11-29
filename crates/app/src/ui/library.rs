//! The Library view: a header with the folder, and a grid of album-art cards.
//!
//! A card is the file's own embedded cover (or a deterministic colour placeholder), its
//! title, its artist and its length. Clicking a card plays it; the grid is the primary way
//! into a folder, which is what makes this a player rather than a transport for one file.

use eframe::egui;

use crate::scan::{self, TrackRow};

use super::art::{self, TextureCache};
use super::theme;

/// The smallest a card may be, so a narrow window wraps to fewer columns rather than
/// squeezing covers illegibly.
const CARD_MIN: f32 = 140.0;
/// The gap between cards, and the height the two text lines under a cover take.
const CARD_GAP: f32 = 12.0;
const CAPTION_HEIGHT: f32 = 34.0;

/// What a click on a card asked for.
pub enum Action {
    None,
    /// Play this row now.
    Play(TrackRow),
}

/// The library header and card grid. Returns what the user asked for this frame.
///
/// `rows` are the cards read so far; `progress` is `(done, total)` while a scan runs, so the
/// header can say it is still filling. The cover of what is playing is marked with a ring.
pub fn show(
    ui: &mut egui::Ui,
    rows: &[TrackRow],
    folder: Option<&std::path::Path>,
    progress: Option<(usize, usize)>,
    now_playing: Option<&std::path::Path>,
    textures: &mut TextureCache,
) -> Action {
    let mut action = Action::None;

    ui.horizontal(|ui| {
        let title = folder
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "No folder".to_string());
        ui.label(
            egui::RichText::new("Library")
                .size(theme::title_size())
                .strong(),
        );
        ui.add_space(theme::GAP_SMALL);
        ui.label(
            egui::RichText::new(title)
                .size(theme::caption_size())
                .color(theme::TEXT_WEAK),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if let Some((done, total)) = progress {
                let text = if total > 0 {
                    format!("scanning {done} / {total}")
                } else {
                    "scanning...".to_string()
                };
                ui.label(
                    egui::RichText::new(text)
                        .size(theme::caption_size())
                        .color(theme::TEXT_WEAK),
                );
            } else if !rows.is_empty() {
                ui.label(
                    egui::RichText::new(format!("{} tracks", rows.len()))
                        .size(theme::caption_size())
                        .color(theme::TEXT_WEAK),
                );
            }
        });
    });
    ui.add_space(theme::GAP_SMALL);

    if rows.is_empty() {
        let message = if progress.is_some() {
            "reading the folder..."
        } else if folder.is_some() {
            "no audio files in this folder"
        } else {
            "open a folder to see its files"
        };
        ui.add_space(40.0);
        ui.vertical_centered(|ui| {
            ui.label(egui::RichText::new(message).color(theme::TEXT_WEAK));
        });
        return action;
    }

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let available = ui.available_width();
            let columns = ((available + CARD_GAP) / (CARD_MIN + CARD_GAP))
                .floor()
                .max(1.0) as usize;
            let card_width =
                ((available - CARD_GAP * (columns as f32 - 1.0)) / columns as f32).max(40.0);
            let cover = card_width;

            for chunk in rows.chunks(columns) {
                ui.horizontal(|ui| {
                    for row in chunk {
                        if card(ui, row, cover, now_playing, textures).clicked() {
                            action = Action::Play(row.clone());
                        }
                    }
                });
                ui.add_space(CARD_GAP);
            }
        });
    action
}

/// One card. Returns the click response for the whole card area.
fn card(
    ui: &mut egui::Ui,
    row: &TrackRow,
    cover: f32,
    now_playing: Option<&std::path::Path>,
    textures: &mut TextureCache,
) -> egui::Response {
    let width = cover + 4.0;
    let height = cover + CAPTION_HEIGHT + 8.0;
    let (rect, response) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::click());
    let hovered = response.hovered();
    let playing = now_playing.is_some_and(|path| path == row.path);

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let surface = if hovered {
            theme::CARD_HOVER
        } else {
            theme::CARD
        };
        painter.rect_filled(rect, egui::Rounding::same(8.0), surface);

        let cover_rect =
            egui::Rect::from_min_size(rect.min + egui::vec2(2.0, 2.0), egui::vec2(cover, cover));
        let texture = match &row.art {
            Some(picture) => textures.cover(ui.ctx(), picture),
            None => Some(art::placeholder(ui.ctx(), &row.title)),
        };
        if let Some(texture) = texture {
            let aspect = texture.size_vec2().x / texture.size_vec2().y.max(1.0);
            let fitted = fit(cover_rect, aspect);
            painter.image(
                texture.id(),
                fitted,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
            // The initials sit over the colour field so an artless file still reads as art.
            if row.art.is_none() {
                painter.text(
                    fitted.center(),
                    egui::Align2::CENTER_CENTER,
                    art::initials(&row.title),
                    egui::FontId::proportional(cover * 0.28),
                    theme::TEXT.gamma_multiply(0.8),
                );
            }
        } else {
            painter.rect_filled(cover_rect, egui::Rounding::same(6.0), theme::LINE);
        }
        if playing {
            painter.rect_stroke(
                cover_rect.expand(1.0),
                egui::Rounding::same(7.0),
                egui::Stroke::new(2.0_f32, theme::ACCENT),
            );
        }

        let title_pos = egui::pos2(rect.left() + 6.0, cover_rect.bottom() + 6.0);
        let title = clip(&row.title, width - 12.0, theme::card_title_size());
        painter.text(
            title_pos,
            egui::Align2::LEFT_TOP,
            title,
            egui::FontId::proportional(theme::card_title_size()),
            if playing { theme::ACCENT } else { theme::TEXT },
        );
        let subtitle = scan::subtitle(row);
        let subtitle = if subtitle.is_empty() {
            scan::format_duration(row.duration_secs)
        } else {
            subtitle
        };
        painter.text(
            egui::pos2(rect.left() + 6.0, cover_rect.bottom() + 22.0),
            egui::Align2::LEFT_TOP,
            clip(&subtitle, width - 12.0, theme::caption_size()),
            egui::FontId::proportional(theme::caption_size()),
            theme::TEXT_WEAK,
        );
    }
    response
}

/// Fit an image of `aspect` (width/height) inside `area`, centred, so a wide thumbnail is
/// not stretched into a square.
fn fit(area: egui::Rect, aspect: f32) -> egui::Rect {
    if aspect <= 0.0 {
        return area;
    }
    let (mut width, mut height) = (area.width(), area.width() / aspect);
    if height > area.height() {
        height = area.height();
        width = height * aspect;
    }
    egui::Rect::from_center_size(area.center(), egui::vec2(width, height))
}

/// A crude width clip, so a long title does not run under its neighbour. Characters are
/// estimated from the font size rather than measured, which is enough for a card caption.
fn clip(text: &str, max_width: f32, size: f32) -> String {
    let per_char = size * 0.55;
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
    fn given_a_long_title_when_clipped_then_it_ends_in_an_ellipsis_and_fits() {
        let clipped = clip(
            "A Very Long Track Title That Will Not Fit In A Card",
            120.0,
            13.0,
        );
        assert!(clipped.ends_with('.'));
        assert!(clipped.chars().count() <= (120.0 / (13.0 * 0.55)) as usize);
    }

    #[test]
    fn given_a_short_title_when_clipped_then_it_is_unchanged() {
        assert_eq!(clip("Short", 200.0, 13.0), "Short");
    }

    #[test]
    fn given_a_wide_image_when_fitted_then_it_keeps_its_aspect_and_centres() {
        let area = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(100.0, 100.0));
        let fitted = fit(area, 2.0);
        assert!((fitted.width() - 100.0).abs() < 1e-3);
        assert!((fitted.height() - 50.0).abs() < 1e-3);
        assert!((fitted.center() - area.center()).length() < 1e-3);
    }
}
