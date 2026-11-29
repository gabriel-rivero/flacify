//! Album art and thumbnails as egui textures.
//!
//! A cover is bytes in a tag and a thumbnail is a file a download wrote. Both arrive as
//! whatever the container used (JPEG, PNG, WebP), so `image` decodes them to a
//! [`egui::ColorImage`] and the context uploads one texture per source. The cache is keyed
//! by the source and bounded, because a folder of thousands of covers would otherwise hold
//! a texture each for the life of the window: the least recently used is dropped past the
//! cap, and a card that scrolls back re-decodes.
//!
//! Decoding runs on the UI thread on first sight of an image. That is bounded work (one
//! cover is small) and happens once per source; a separate decode thread would buy nothing
//! at the size a card draws.

use std::collections::HashMap;
use std::path::Path;

use eframe::egui;

use crate::decode::Picture;

/// How many textures are kept. Enough for a screenful of cards at several sizes, small
/// enough that a very long folder does not grow without bound.
const CAP: usize = 256;

/// The largest edge an image is decoded to, in pixels. A card is a few hundred pixels, so
/// decoding a 3000-pixel album scan at full size would cost memory to draw nothing.
const MAX_EDGE: u32 = 512;

/// What an image is keyed by: a file's path and modified time, or an embedded picture's
/// own bytes. A changed file gives a new key, so a re-tag shows the new art.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Source {
    File {
        path: std::path::PathBuf,
        stamp: u64,
    },
    Bytes(u64),
}

#[derive(Default)]
pub struct TextureCache {
    textures: HashMap<Source, egui::TextureHandle>,
    /// Insertion-ordered keys, oldest first, for eviction.
    lru: Vec<Source>,
}

impl TextureCache {
    /// The texture for an embedded picture, decoding it once per distinct byte string.
    pub fn cover(&mut self, ctx: &egui::Context, picture: &Picture) -> Option<egui::TextureHandle> {
        let key = Source::Bytes(hash(&picture.bytes));
        self.get_or_load(ctx, key, || decode(&picture.bytes))
    }

    /// The texture for a thumbnail file, re-read when its modified time changes.
    pub fn file(&mut self, ctx: &egui::Context, path: &Path) -> Option<egui::TextureHandle> {
        let stamp = std::fs::metadata(path)
            .ok()
            .and_then(|meta| meta.modified().ok())
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|since| since.as_secs())
            .unwrap_or(0);
        let key = Source::File {
            path: path.to_path_buf(),
            stamp,
        };
        self.get_or_load(ctx, key, || {
            std::fs::read(path).ok().and_then(|bytes| decode(&bytes))
        })
    }

    fn get_or_load(
        &mut self,
        ctx: &egui::Context,
        key: Source,
        load: impl FnOnce() -> Option<egui::ColorImage>,
    ) -> Option<egui::TextureHandle> {
        if let Some(texture) = self.textures.get(&key) {
            // Touch it so eviction removes something older.
            if let Some(at) = self.lru.iter().position(|entry| entry == &key) {
                let key = self.lru.remove(at);
                self.lru.push(key);
            }
            return Some(texture.clone());
        }
        let image = load()?;
        let name = format!("art-{}", self.textures.len());
        let texture = ctx.load_texture(name, image, egui::TextureOptions::LINEAR);
        if self.lru.len() >= CAP {
            if let Some(oldest) = (!self.lru.is_empty()).then(|| self.lru.remove(0)) {
                self.textures.remove(&oldest);
            }
        }
        self.lru.push(key.clone());
        self.textures.insert(key, texture.clone());
        Some(texture)
    }
}

/// A placeholder for a card with no art: a square in a colour derived from the title. The
/// title's initials are drawn by the card as text over this texture, so the texture is just
/// the colour field. Deterministic, so the same track always looks the same.
pub fn placeholder(ctx: &egui::Context, title: &str) -> egui::TextureHandle {
    let colour = tint(title);
    let size = [128usize, 128];
    let image = egui::ColorImage::new(size, colour);
    ctx.load_texture(
        format!("placeholder-{colour:?}"),
        image,
        egui::TextureOptions::LINEAR,
    )
}

/// A stable colour for a title: a hue from its hash, mid-saturation and mid-brightness so
/// text stays readable over it.
pub fn tint(title: &str) -> egui::Color32 {
    let hash = fnv(title.as_bytes());
    let hue = (hash % 360) as f32 / 360.0;
    let (r, g, b) = hsv_to_rgb(hue, 0.42, 0.36);
    egui::Color32::from_rgb(r, g, b)
}

/// The two characters a placeholder shows: first letters of the first two words, or the
/// first two characters of a single-word title.
pub fn initials(title: &str) -> String {
    let words: Vec<&str> = title
        .split_whitespace()
        .filter(|word| !word.is_empty())
        .collect();
    let mut out = String::new();
    match words.as_slice() {
        [] => out.push('?'),
        [one] => out.extend(one.chars().take(2)),
        [first, second, ..] => {
            out.extend(first.chars().take(1));
            out.extend(second.chars().take(1));
        }
    }
    out.to_uppercase()
}

fn decode(bytes: &[u8]) -> Option<egui::ColorImage> {
    let image = image::load_from_memory(bytes).ok()?;
    let (width, height) = (image.width(), image.height());
    let image = if width.max(height) > MAX_EDGE {
        let scale = MAX_EDGE as f32 / width.max(height) as f32;
        image.resize(
            (width as f32 * scale) as u32,
            (height as f32 * scale) as u32,
            image::imageops::FilterType::Triangle,
        )
    } else {
        image
    };
    let rgba = image.to_rgba8();
    let size = [rgba.width() as usize, rgba.height() as usize];
    Some(egui::ColorImage::from_rgba_unmultiplied(
        size,
        rgba.as_raw(),
    ))
}

fn hash(bytes: &[u8]) -> u64 {
    fnv(bytes)
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (u8, u8, u8) {
    let i = (h * 6.0).floor();
    let f = h * 6.0 - i;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    let (r, g, b) = match (i as i32) % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    ((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn given_the_same_title_when_tinted_twice_then_the_colour_is_identical() {
        assert_eq!(tint("Weight of the World"), tint("Weight of the World"));
        assert_ne!(tint("Weight of the World"), tint("PROI PROI"));
    }

    #[test]
    fn given_titles_when_initials_are_taken_then_the_first_two_words_win() {
        assert_eq!(initials("Weight of the World"), "WO");
        assert_eq!(initials("PROI PROI"), "PP");
        assert_eq!(initials("single"), "SI");
        assert_eq!(initials("   "), "?");
    }

    #[test]
    fn given_garbage_bytes_when_decoded_then_there_is_no_image_rather_than_a_panic() {
        assert!(decode(b"not an image").is_none());
    }

    #[test]
    fn given_a_png_when_decoded_then_it_becomes_a_colour_image_with_its_size() {
        let bytes = [
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x1F, 0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41, 0x54, 0x78,
            0x9C, 0x63, 0x00, 0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00,
            0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        let image = decode(&bytes).expect("a valid PNG");
        assert_eq!(image.size, [1, 1]);
    }

    #[test]
    fn given_two_byte_strings_when_hashed_then_the_key_differs() {
        assert_eq!(hash(b"abc"), hash(b"abc"));
        assert_ne!(hash(b"abc"), hash(b"abd"));
    }
}
