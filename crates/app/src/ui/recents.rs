//! The YouTube view: the URL box, and a grid of what has been played lately.
//!
//! The grid is the mirror of the Library for remote tracks: each card is a downloaded
//! track's thumbnail, its title and artist, with the same click-to-play. A card whose
//! download was evicted shows a placeholder and re-fetches when clicked, because the fetch
//! already treats a missing file as "download it again". A `Radio` button on each card
//! expands that track into its mix, which is how a seed becomes a session.

use std::path::PathBuf;

use eframe::egui;

use crate::store::Played;

use super::art::{self, TextureCache};
use super::theme;

/// The aspect a YouTube thumbnail has (16:9), so the cards are laid out wide.
const CARD_MIN: f32 = 200.0;
const CARD_GAP: f32 = 14.0;
const THUMB_ASPECT: f32 = 16.0 / 9.0;
const CAPTION_HEIGHT: f32 = 46.0;

/// What the view asked for this frame.
pub enum Action {
    None,
    /// Play this recent again, fetching if its file is gone.
    Play(Played),
    /// Expand this recent into its radio mix.
    Radio(Played),
    /// Take the URL box's contents (empty string means the box was submitted).
    Submit(String),
}

/// Draw the URL box and the recents grid. `url` and `radio` are the box's live state.
pub fn show(
    ui: &mut egui::Ui,
    url: &mut String,
    radio: &mut bool,
    recents: &[Played],
    busy: Option<&str>,
    textures: &mut TextureCache,
) -> Action {
    let mut action = Action::None;

    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("YouTube")
                .size(theme::title_size())
                .strong(),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if let Some(label) = busy {
                ui.label(
                    egui::RichText::new(label)
                        .size(theme::caption_size())
                        .color(theme::TEXT_WEAK),
                );
            }
        });
    });
    ui.add_space(theme::GAP_SMALL);

    ui.horizontal(|ui| {
        let response = ui.add(
            egui::TextEdit::singleline(url)
                .hint_text("paste a YouTube or yt-dlp URL")
                .desired_width((ui.available_width() - 170.0).max(80.0)),
        );
        let entered =
            response.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
        let ready = !url.trim().is_empty() && busy.is_none();
        if ui
            .add_enabled(ready, egui::Button::new("Play URL"))
            .clicked()
            || (entered && ready)
        {
            action = Action::Submit(url.clone());
        }
        ui.checkbox(radio, "radio");
    });
    ui.add_space(theme::GAP);

    if recents.is_empty() {
        ui.add_space(40.0);
        ui.vertical_centered(|ui| {
            ui.label(
                egui::RichText::new(
                    "nothing played yet - paste a link, or play something from the library",
                )
                .color(theme::TEXT_WEAK),
            );
        });
        return action;
    }

    ui.label(
        egui::RichText::new("Recently played")
            .size(theme::caption_size())
            .color(theme::TEXT_WEAK),
    );
    ui.add_space(theme::GAP_SMALL);

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let available = ui.available_width();
            let columns = ((available + CARD_GAP) / (CARD_MIN + CARD_GAP))
                .floor()
                .max(1.0) as usize;
            let card_width =
                ((available - CARD_GAP * (columns as f32 - 1.0)) / columns as f32).max(60.0);
            for chunk in recents.chunks(columns) {
                ui.horizontal(|ui| {
                    for played in chunk {
                        match card(ui, played, card_width, textures) {
                            CardAction::Play => action = Action::Play(played.clone()),
                            CardAction::Radio => action = Action::Radio(played.clone()),
                            CardAction::None => {}
                        }
                    }
                });
                ui.add_space(CARD_GAP);
            }
        });
    action
}

enum CardAction {
    None,
    Play,
    Radio,
}

fn card(ui: &mut egui::Ui, played: &Played, width: f32, textures: &mut TextureCache) -> CardAction {
    let thumb_height = width / THUMB_ASPECT;
    let height = thumb_height + CAPTION_HEIGHT;
    let (rect, response) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::click());
    let mut action = if response.clicked() {
        CardAction::Play
    } else {
        CardAction::None
    };

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let surface = if response.hovered() {
            theme::CARD_HOVER
        } else {
            theme::CARD
        };
        painter.rect_filled(rect, egui::Rounding::same(8.0), surface);
        let thumb = egui::Rect::from_min_size(
            rect.min + egui::vec2(2.0, 2.0),
            egui::vec2(width - 4.0, thumb_height - 4.0),
        );
        let texture = played
            .thumbnail
            .as_ref()
            .and_then(|path| textures.file(ui.ctx(), &PathBuf::from(path)))
            .or_else(|| Some(art::placeholder(ui.ctx(), &played.title)));
        if let Some(texture) = texture {
            let aspect = texture.size_vec2().x / texture.size_vec2().y.max(1.0);
            painter.image(
                texture.id(),
                fit(thumb, aspect),
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        } else {
            painter.rect_filled(thumb, egui::Rounding::same(6.0), theme::LINE);
        }

        painter.text(
            egui::pos2(rect.left() + 6.0, thumb.bottom() + 5.0),
            egui::Align2::LEFT_TOP,
            clip(&played.title, width - 12.0, theme::card_title_size()),
            egui::FontId::proportional(theme::card_title_size()),
            theme::TEXT,
        );
        let artist = played.artist.clone().unwrap_or_default();
        painter.text(
            egui::pos2(rect.left() + 6.0, thumb.bottom() + 22.0),
            egui::Align2::LEFT_TOP,
            clip(&artist, width - 12.0, theme::caption_size()),
            egui::FontId::proportional(theme::caption_size()),
            theme::TEXT_WEAK,
        );

        // The Radio button only makes sense for a YouTube video, which is what a video id is.
        if played.video_id.is_some() {
            let button = egui::Rect::from_min_size(
                egui::pos2(rect.right() - 58.0, thumb.bottom() + 22.0),
                egui::vec2(52.0, 18.0),
            );
            let hovered = ui.rect_contains_pointer(button);
            painter.rect_filled(
                button,
                egui::Rounding::same(4.0),
                if hovered { theme::ACCENT } else { theme::LINE },
            );
            painter.text(
                button.center(),
                egui::Align2::CENTER_CENTER,
                "Radio",
                egui::FontId::proportional(theme::caption_size()),
                if hovered {
                    theme::BACKGROUND
                } else {
                    theme::TEXT
                },
            );
            if hovered && response.clicked() {
                action = CardAction::Radio;
            }
        }
    }
    action
}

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
