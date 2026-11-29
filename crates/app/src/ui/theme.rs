//! The window's colours, spacing and type scale, in one place.
//!
//! The shell is dark, like a music player rather than a settings dialog: a near-black canvas,
//! a slightly raised surface for cards and bars, one accent for the thing that is playing,
//! and a second accent reserved for the A/B switch so it never reads as decoration. Nothing
//! here is loaded at runtime or themed by the user yet; it is the token set the whole window
//! draws from, so a later theme is a change to this file and not to every widget.

use eframe::egui;

/// The canvas behind everything.
pub const BACKGROUND: egui::Color32 = egui::Color32::from_rgb(16, 17, 20);
/// Panels and bars that sit on the canvas: the top bar, the side rail, the bottom bar.
pub const SURFACE: egui::Color32 = egui::Color32::from_rgb(24, 26, 31);
/// A raised card, one step above the surface.
pub const CARD: egui::Color32 = egui::Color32::from_rgb(32, 35, 41);
/// A card under the pointer.
pub const CARD_HOVER: egui::Color32 = egui::Color32::from_rgb(42, 46, 54);
/// Body text.
pub const TEXT: egui::Color32 = egui::Color32::from_rgb(232, 234, 238);
/// Secondary text: the artist line, captions, the queue counter.
pub const TEXT_WEAK: egui::Color32 = egui::Color32::from_rgb(148, 155, 166);
/// Hairlines and the inactive part of a bar.
pub const LINE: egui::Color32 = egui::Color32::from_rgb(48, 52, 60);
/// The accent for what is playing: the seek fill, the selected card's ring, the nav marker.
pub const ACCENT: egui::Color32 = egui::Color32::from_rgb(64, 200, 180);
/// The A/B switch's own accent, kept distinct from [`ACCENT`] so the product's control is
/// never confused with the transport.
pub const SWITCH: egui::Color32 = egui::Color32::from_rgb(236, 196, 96);
/// Warnings and errors.
pub const WARN: egui::Color32 = egui::Color32::from_rgb(220, 120, 90);

/// A gap between major regions, and the smaller one inside a region.
pub const GAP: f32 = 12.0;
pub const GAP_SMALL: f32 = 6.0;

/// The fixed heights the shell reserves.
pub const TOP_BAR: f32 = 52.0;
pub const BOTTOM_BAR: f32 = 96.0;

/// The default window, which is resizable and larger than the old fixed column.
pub const WINDOW_SIZE: [f32; 2] = [1180.0, 780.0];
pub const WINDOW_MIN: [f32; 2] = [900.0, 620.0];

/// Install the token set as egui's style, once, when the window starts.
///
/// Sets the dark visuals, the spacing and the widget rounding so the stock widgets draw in
/// the same language as the custom-painted cards and bars. Called from [`super::run`] and
/// [`super::run_empty`] before the first frame.
pub fn install(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BACKGROUND;
    visuals.window_fill = SURFACE;
    visuals.extreme_bg_color = BACKGROUND;
    visuals.faint_bg_color = CARD;
    visuals.override_text_color = Some(TEXT);
    visuals.widgets.noninteractive.bg_fill = SURFACE;
    visuals.widgets.inactive.bg_fill = CARD;
    visuals.widgets.inactive.fg_stroke.color = TEXT;
    visuals.widgets.hovered.bg_fill = CARD_HOVER;
    visuals.widgets.active.bg_fill = ACCENT;
    visuals.selection.bg_fill = ACCENT.gamma_multiply(0.35);
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(GAP_SMALL, GAP_SMALL);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.visuals.widgets.inactive.rounding = egui::Rounding::same(6.0);
    style.visuals.widgets.hovered.rounding = egui::Rounding::same(6.0);
    style.visuals.widgets.active.rounding = egui::Rounding::same(6.0);
    ctx.set_style(style);
}

/// A heading size for a view title, and the size under it for a card's title.
pub fn title_size() -> f32 {
    18.0
}

pub fn card_title_size() -> f32 {
    13.0
}

pub fn caption_size() -> f32 {
    11.0
}
