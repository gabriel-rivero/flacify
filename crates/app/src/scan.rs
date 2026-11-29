//! The library: the audio files in one folder, each with the facts a card shows.
//!
//! The list is flat and sorted, the same set `batch::audio_files` walks, so a folder means
//! the same thing to the library and to `flacify batch`. Every file is read with `lofty`
//! for its tags, duration and embedded picture; a file that cannot be read is skipped with
//! a note rather than failing the scan, because one broken tag must not empty the view.
//!
//! Reading is the slow part (a tag read per file), so the caller runs this off the UI
//! thread and fills the grid as rows arrive.

use std::path::{Path, PathBuf};

use crate::batch;
use crate::decode::{self, Picture};

/// One file in the library, everything a card draws without touching the disk again.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackRow {
    pub path: PathBuf,
    pub title: String,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub duration_secs: Option<f64>,
    /// The embedded cover, if the file carries one.
    pub art: Option<Picture>,
}

impl TrackRow {
    /// The name a card falls back to when the file has no title tag.
    fn unnamed(path: &Path) -> String {
        path.file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string())
    }
}

/// Read one file's card. `Err` when the file cannot be opened at all.
pub fn read(path: &Path) -> std::io::Result<TrackRow> {
    // `tags` returns defaults for a file `lofty` cannot parse; the metadata call is what
    // tells a missing file apart from a tagless one.
    std::fs::metadata(path)?;
    let tags = decode::tags(path);
    Ok(TrackRow {
        title: tags.title.unwrap_or_else(|| TrackRow::unnamed(path)),
        artist: tags.artist,
        album: tags.album,
        duration_secs: tags.duration_secs,
        art: tags.picture,
        path: path.to_path_buf(),
    })
}

/// Scan a whole folder. `progress` is called with `(done, total)` after each file, so the
/// window can show the grid filling; it is not a hot path, one call per file is fine.
/// [`scan_in_background`] is the window's path; this is the blocking form the tests use and
/// a future `--library` report could share.
#[allow(dead_code)]
pub fn scan(folder: &Path, progress: &mut dyn FnMut(usize, usize)) -> Vec<TrackRow> {
    let files = batch::audio_files(folder);
    let total = files.len();
    let mut rows = Vec::with_capacity(total);
    for (index, path) in files.iter().enumerate() {
        match read(path) {
            Ok(row) => rows.push(row),
            Err(error) => {
                tracing::warn!(path = %path.display(), %error, "skipping an unreadable file");
            }
        }
        progress(index + 1, total);
    }
    rows
}

/// One message from a background scan: a card as it is read, then the total.
#[derive(Debug)]
pub enum Scanned {
    /// One readable file.
    Row(TrackRow),
    /// A file that could not be read, with the reason, so a scan can say what it skipped.
    Failed { path: PathBuf, error: String },
    /// Every file has been tried; the count is how many were considered.
    Done(usize),
}

/// Scan a folder on a background thread, sending each row as soon as it is read.
///
/// The window fills its grid from the receiver rather than waiting for the whole folder, so
/// a large directory shows its first cards immediately and never freezes the UI. Returns the
/// receiver; the thread ends when the folder is walked.
pub fn scan_in_background(folder: &Path) -> std::sync::mpsc::Receiver<Scanned> {
    let (sender, receiver) = std::sync::mpsc::channel();
    let folder = folder.to_path_buf();
    std::thread::spawn(move || {
        let files = batch::audio_files(&folder);
        let total = files.len();
        for path in &files {
            let message = match read(path) {
                Ok(row) => Scanned::Row(row),
                Err(error) => {
                    tracing::warn!(path = %path.display(), %error, "skipping an unreadable file");
                    Scanned::Failed {
                        path: path.clone(),
                        error: error.to_string(),
                    }
                }
            };
            if sender.send(message).is_err() {
                return;
            }
        }
        let _ = sender.send(Scanned::Done(total));
    });
    receiver
}

/// A card's secondary line: the artist, else the album, else blank.
pub fn subtitle(row: &TrackRow) -> String {
    row.artist
        .clone()
        .or_else(|| row.album.clone())
        .unwrap_or_default()
}

/// `m:ss`, or `h:mm:ss` past an hour, for a duration a card or the transport shows.
pub fn format_duration(seconds: Option<f64>) -> String {
    let Some(seconds) = seconds.filter(|value| value.is_finite() && *value >= 0.0) else {
        return String::new();
    };
    let total = seconds.round() as u64;
    let (hours, minutes, secs) = (total / 3600, (total % 3600) / 60, total % 60);
    if hours > 0 {
        format!("{hours}:{minutes:02}:{secs:02}")
    } else {
        format!("{minutes}:{secs:02}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "flacify-scan-{name}-{}-{}",
            std::process::id(),
            crate::store::now_secs()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("a temp dir");
        root
    }

    /// A one-second silent 16-bit WAV with the given tags (and a cover when asked).
    fn write_tagged_wav(path: &Path, title: &str, artist: &str, with_art: bool) {
        use lofty::config::WriteOptions;
        use lofty::file::{AudioFile, TaggedFileExt};
        use lofty::tag::{Accessor, Tag, TagType};

        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).expect("a WAV");
        for _ in 0..48_000 {
            writer.write_sample(0i16).expect("a sample");
        }
        // `finalize` consumes the writer and closes the file, which Windows needs before it
        // can be reopened for tagging.
        writer.finalize().expect("finalised");

        let mut tagged = lofty::read_from_path(path).expect("a readable file");
        // RIFF INFO has no picture frame, so a file with art is tagged with ID3v2, which WAV
        // carries and is what a real cover-bearing MP3/WAV uses.
        let tag_type = if with_art {
            TagType::Id3v2
        } else {
            TagType::RiffInfo
        };
        let mut tag = Tag::new(tag_type);
        tag.set_title(title.to_string());
        tag.set_artist(artist.to_string());
        if with_art {
            let picture = lofty::picture::Picture::new_unchecked(
                lofty::picture::PictureType::CoverFront,
                Some(lofty::picture::MimeType::Png),
                None,
                png_bytes(),
            );
            tag.push_picture(picture);
        }
        tagged.insert_tag(tag);
        // `save_to_path` reopens the file itself, so nothing is held open from the WAV writer.
        tagged
            .save_to_path(path, WriteOptions::default())
            .expect("saved");
    }

    /// A 1×1 PNG, so the picture path is exercised without a real cover.
    fn png_bytes() -> Vec<u8> {
        vec![
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x1F, 0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41, 0x54, 0x78,
            0x9C, 0x63, 0x00, 0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00,
            0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ]
    }

    #[test]
    fn given_a_tagged_file_when_read_then_the_card_carries_its_title_artist_and_length() {
        let root = temp("read");
        let path = root.join("one.wav");
        write_tagged_wav(&path, "A Title", "An Artist", false);
        let row = read(&path).expect("readable");
        assert_eq!(row.title, "A Title");
        assert_eq!(row.artist.as_deref(), Some("An Artist"));
        assert!(
            row.duration_secs.unwrap_or_default() >= 0.9,
            "{:?}",
            row.duration_secs
        );
        assert!(row.art.is_none(), "no picture was written");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn given_a_file_with_art_when_read_then_the_picture_bytes_are_kept() {
        let root = temp("art");
        let path = root.join("cover.wav");
        write_tagged_wav(&path, "Titled", "Artist", true);
        let row = read(&path).expect("readable");
        let art = row.art.expect("an embedded picture");
        assert!(art.mime.starts_with("image/"), "{}", art.mime);
        assert!(
            art.bytes.starts_with(&[0x89, b'P', b'N', b'G']),
            "PNG bytes"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn given_a_tagless_file_when_read_then_the_name_becomes_the_title() {
        let root = temp("tagless");
        let path = root.join("Untitled Track.wav");
        write_tagged_wav(&path, "", "", false);
        let row = read(&path).expect("readable");
        assert_eq!(row.title, "Untitled Track", "the stem is the fallback");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn given_a_folder_with_audio_and_other_files_when_scanned_then_only_audio_is_listed() {
        let root = temp("folder");
        write_tagged_wav(&root.join("a.wav"), "A", "X", false);
        write_tagged_wav(&root.join("b.wav"), "B", "Y", false);
        std::fs::write(root.join("notes.txt"), b"hi").expect("a stray file");
        let mut seen = 0;
        let rows = scan(&root, &mut |_, _| seen += 1);
        assert_eq!(rows.len(), 2, "the text file is not audio");
        assert_eq!(seen, 2, "progress is reported per audio file");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn given_an_empty_folder_when_scanned_then_there_are_no_rows() {
        let root = temp("empty");
        let rows = scan(&root, &mut |_, _| {});
        assert!(rows.is_empty());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn given_a_missing_file_when_read_then_it_is_an_error_not_a_blank_card() {
        let root = temp("missing");
        assert!(read(&root.join("gone.wav")).is_err());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn given_durations_when_formatted_then_hours_only_appear_when_there_are_any() {
        assert_eq!(format_duration(Some(0.0)), "0:00");
        assert_eq!(format_duration(Some(5.4)), "0:05");
        assert_eq!(format_duration(Some(65.0)), "1:05");
        assert_eq!(format_duration(Some(3665.0)), "1:01:05");
        assert_eq!(format_duration(None), "");
        assert_eq!(format_duration(Some(f64::NAN)), "");
    }

    #[test]
    fn given_a_row_with_an_artist_and_an_album_when_subtitled_then_the_artist_wins() {
        let row = TrackRow {
            path: PathBuf::from("x"),
            title: "t".to_string(),
            artist: Some("a".to_string()),
            album: Some("b".to_string()),
            duration_secs: None,
            art: None,
        };
        assert_eq!(subtitle(&row), "a");
        let no_artist = TrackRow {
            artist: None,
            ..row
        };
        assert_eq!(subtitle(&no_artist), "b");
    }
}
