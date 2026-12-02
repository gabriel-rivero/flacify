//! The local library: the tracks under one folder, with the tags and artwork a list needs.
//!
//! The index is a cache of a directory walk, not a database. A rescan reads `mtime` and
//! size for every file and re-reads tags only for the ones that changed, so adding one
//! file to a large folder costs one file's worth of work. Deleting the index is always
//! safe: the next scan rebuilds it.

use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::batch;
use crate::decode;
use crate::setup::Paths;

/// The index format. Bump it when [`TrackRow`] changes shape, so an old file is discarded
/// rather than silently missing a field.
pub const INDEX_VERSION: u32 = 1;

/// One track in the library.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackRow {
    pub path: PathBuf,
    /// Seconds since the epoch, and the byte size: what decides whether a rescan re-reads
    /// this file's tags.
    pub modified: u64,
    pub bytes: u64,
    /// The file name, always present, and what the list shows when there are no tags.
    pub name: String,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub year: Option<u32>,
    pub track_no: Option<u32>,
    pub duration_secs: Option<f64>,
    /// File name in the artwork cache, when the file carries embedded art.
    pub art: Option<String>,
}

impl TrackRow {
    /// What to show as the track's name: its title tag, else its file name.
    pub fn display_title(&self) -> &str {
        self.title.as_deref().unwrap_or(&self.name)
    }
}

/// A scanned folder.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Index {
    pub version: u32,
    pub root: PathBuf,
    pub tracks: Vec<TrackRow>,
}

/// What a scan did, for the header line.
#[derive(Debug, Clone, Default)]
pub struct ScanSummary {
    pub tracks: usize,
    /// Files whose tags were read because they were new or changed.
    pub read: usize,
    /// Files that kept their previous row.
    pub kept: usize,
    pub problems: Vec<batch::Problem>,
}

impl Index {
    /// The index file for an install.
    pub fn path(paths: &Paths) -> PathBuf {
        paths.root().join("library").join("index.json")
    }

    /// Where artwork extracted from files is cached.
    pub fn art_dir(paths: &Paths) -> PathBuf {
        paths.root().join("library").join("art")
    }

    /// The saved index, or an empty one when there is none, it is stale, or it is corrupt.
    pub fn load(paths: &Paths) -> Self {
        let path = Self::path(paths);
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Self::empty();
        };
        match serde_json::from_str::<Index>(&text) {
            Ok(index) if index.version == INDEX_VERSION => index,
            Ok(_) => Self::empty(),
            Err(error) => {
                tracing::warn!(
                    "{} is not a readable index ({error}); rescanning",
                    path.display()
                );
                Self::empty()
            }
        }
    }

    fn empty() -> Self {
        Self {
            version: INDEX_VERSION,
            root: PathBuf::new(),
            tracks: Vec::new(),
        }
    }

    pub fn save(&self, paths: &Paths) -> Result<()> {
        let path = Self::path(paths);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let text = serde_json::to_string(self).context("encoding the index")?;
        std::fs::write(&path, text).with_context(|| format!("writing {}", path.display()))
    }

    /// Scan `root`, re-reading tags only for files that are new or changed since `previous`.
    ///
    /// Returns the new index and what the scan did. Files that disappeared are simply
    /// absent from the result.
    pub fn scan(root: &Path, previous: &Index, paths: &Paths) -> (Self, ScanSummary) {
        let mut walked = Vec::new();
        let mut problems = Vec::new();
        batch::walk_audio(root, &mut walked, &mut problems);
        walked.sort();

        let known: std::collections::HashMap<&Path, &TrackRow> = previous
            .tracks
            .iter()
            .map(|row| (row.path.as_path(), row))
            .collect();

        let mut summary = ScanSummary::default();
        let art_dir = Self::art_dir(paths);
        let mut tracks = Vec::with_capacity(walked.len());
        for path in walked {
            let (modified, bytes) = stamp(&path);
            if let Some(row) = known.get(path.as_path()) {
                if row.modified == modified && row.bytes == bytes {
                    tracks.push((*row).clone());
                    summary.kept += 1;
                    continue;
                }
            }
            tracks.push(row_for(&path, modified, bytes, &art_dir));
            summary.read += 1;
        }

        summary.tracks = tracks.len();
        summary.problems = problems;
        (
            Self {
                version: INDEX_VERSION,
                root: root.to_path_buf(),
                tracks,
            },
            summary,
        )
    }
}

/// A file's mtime in seconds and its size, the pair that decides whether to re-read tags.
fn stamp(path: &Path) -> (u64, u64) {
    let Ok(metadata) = std::fs::metadata(path) else {
        return (0, 0);
    };
    let modified = metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0);
    (modified, metadata.len())
}

/// Read one file's tags, writing its artwork into the cache and keeping only the name.
fn row_for(path: &Path, modified: u64, bytes: u64, art_dir: &Path) -> TrackRow {
    let tags = decode::tags(path);
    let art = tags
        .picture
        .as_deref()
        .and_then(|picture| store_art(picture, art_dir));
    TrackRow {
        path: path.to_path_buf(),
        modified,
        bytes,
        name: path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
        title: tags.title,
        artist: tags.artist,
        album: tags.album,
        year: tags.year,
        track_no: tags.track_no,
        duration_secs: tags.duration_secs,
        art,
    }
}

/// What the now-playing view draws: a cached artwork file name, or a URL it loads itself.
/// The window's CSP allows the YouTube image hosts, which is why `Remote` can be a plain
/// address rather than something proxied through Rust.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Cover {
    Art { name: String },
    Remote { url: String },
}

/// The cover for a playing file: embedded artwork wins, else the download's thumbnail.
/// `downloads` is the root yt-dlp writes `<video id>/` into, which is how a fetched track
/// finds its thumbnail and a local file resolves to none.
pub fn cover_for(path: &Path, downloads: &Path, art_dir: &Path) -> Option<Cover> {
    let tags = crate::decode::tags(path);
    cover_from(tags.picture.as_deref(), path, downloads, art_dir)
}

/// `cover_for` with the embedded picture supplied, so both branches test without a tagged
/// audio fixture.
fn cover_from(
    picture: Option<&[u8]>,
    path: &Path,
    downloads: &Path,
    art_dir: &Path,
) -> Option<Cover> {
    if let Some(name) = picture.and_then(|bytes| store_art(bytes, art_dir)) {
        return Some(Cover::Art { name });
    }
    crate::youtube::thumbnail_of_download(path, downloads).map(|url| Cover::Remote { url })
}

/// Write picture bytes under a content-addressed name, so two tracks on one album share
/// one file. Returns the file name.
fn store_art(picture: &[u8], art_dir: &Path) -> Option<String> {
    if picture.is_empty() {
        return None;
    }
    let name = format!("{}.img", blake3::hash(picture).to_hex());
    let path = art_dir.join(&name);
    if path.exists() {
        return Some(name);
    }
    std::fs::create_dir_all(art_dir).ok()?;
    match std::fs::write(&path, picture) {
        Ok(()) => Some(name),
        Err(error) => {
            tracing::warn!("writing {}: {error}", path.display());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("flacify-library-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("a temp root");
        root
    }

    /// A few hundred bytes symphonia's probe rejects, so the walk keeps it only if the
    /// extension is one it trusts. Enough to exercise the index without a real encode.
    fn touch(dir: &Path, name: &str, bytes: usize) -> PathBuf {
        std::fs::create_dir_all(dir).expect("creating");
        let path = dir.join(name);
        std::fs::write(&path, vec![0u8; bytes]).expect("writing");
        path
    }

    #[test]
    fn given_a_folder_of_audio_when_scanned_then_every_file_is_a_row() {
        let root = temp_root("scan");
        touch(&root, "a.mp3", 2_048);
        touch(&root, "b.flac", 2_048);
        touch(&root, "notes.txt", 16);
        let paths = Paths::at(root.clone());
        let (index, summary) = Index::scan(&root, &Index::empty(), &paths);
        assert_eq!(index.tracks.len(), 2, "the text file is not audio");
        assert_eq!(summary.read, 2);
        assert_eq!(index.root, root);
    }

    #[test]
    fn given_an_unchanged_folder_when_scanned_again_then_no_tags_are_re_read() {
        let root = temp_root("incremental");
        touch(&root, "a.mp3", 2_048);
        let paths = Paths::at(root.clone());
        let (first, _) = Index::scan(&root, &Index::empty(), &paths);
        let (second, summary) = Index::scan(&root, &first, &paths);
        assert_eq!(summary.read, 0, "nothing changed");
        assert_eq!(summary.kept, 1);
        assert_eq!(second.tracks.len(), 1);
    }

    #[test]
    fn given_a_changed_file_when_scanned_then_only_it_is_read_again() {
        let root = temp_root("changed");
        touch(&root, "a.mp3", 2_048);
        touch(&root, "b.mp3", 2_048);
        let paths = Paths::at(root.clone());
        let (first, _) = Index::scan(&root, &Index::empty(), &paths);
        std::fs::write(root.join("a.mp3"), vec![1u8; 4_096]).expect("rewriting");
        let (_, summary) = Index::scan(&root, &first, &paths);
        assert_eq!(summary.read, 1, "only the rewritten file");
        assert_eq!(summary.kept, 1);
    }

    #[test]
    fn given_a_deleted_file_when_scanned_then_it_leaves_the_index() {
        let root = temp_root("deleted");
        touch(&root, "a.mp3", 2_048);
        let gone = touch(&root, "b.mp3", 2_048);
        let paths = Paths::at(root.clone());
        let (first, _) = Index::scan(&root, &Index::empty(), &paths);
        assert_eq!(first.tracks.len(), 2);
        std::fs::remove_file(gone).expect("deleting");
        let (second, _) = Index::scan(&root, &first, &paths);
        assert_eq!(second.tracks.len(), 1);
    }

    #[test]
    fn given_a_saved_index_when_loaded_then_it_round_trips() {
        let root = temp_root("saved");
        touch(&root, "a.mp3", 2_048);
        let paths = Paths::at(root.clone());
        let (index, _) = Index::scan(&root, &Index::empty(), &paths);
        index.save(&paths).expect("saving");
        let loaded = Index::load(&paths);
        assert_eq!(loaded.tracks.len(), 1);
        assert_eq!(loaded.root, root);
    }

    #[test]
    fn given_an_old_index_version_when_loaded_then_it_is_discarded() {
        let root = temp_root("version");
        let paths = Paths::at(root);
        let stale = Index {
            version: INDEX_VERSION + 1,
            root: PathBuf::from("/somewhere"),
            tracks: Vec::new(),
        };
        stale.save(&paths).expect("saving");
        let loaded = Index::load(&paths);
        assert_eq!(loaded.version, INDEX_VERSION);
        assert!(loaded.tracks.is_empty());
    }

    #[test]
    fn given_embedded_picture_bytes_when_stored_twice_then_one_file_is_written() {
        let root = temp_root("art");
        let art_dir = root.join("art");
        let picture = b"\x89PNG\r\n\x1a\nfake-but-stable-bytes";
        let first = store_art(picture, &art_dir).expect("a name");
        let second = store_art(picture, &art_dir).expect("a name");
        assert_eq!(first, second, "the name is the content, so it repeats");
        assert!(art_dir.join(&first).exists());
        let files: Vec<_> = std::fs::read_dir(&art_dir)
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert_eq!(files.len(), 1, "the same picture is stored once");
    }

    #[test]
    fn given_no_picture_when_stored_then_nothing_is_written() {
        let root = temp_root("art-empty");
        assert!(store_art(&[], &root.join("art")).is_none());
    }

    #[test]
    fn given_embedded_art_when_a_cover_is_chosen_then_the_tag_picture_wins_over_the_thumbnail() {
        // A download can carry both, so the precedence is what this pins.
        let root = temp_root("cover-tag");
        let art_dir = root.join("art");
        let downloads = root.join("downloads");
        let path = downloads.join("SM4tQcUt_mQ").join("SM4tQcUt_mQ.m4a");
        let cover = cover_from(
            Some(b"\x89PNG\r\n\x1a\npicture"),
            &path,
            &downloads,
            &art_dir,
        );
        let Some(Cover::Art { name }) = cover else {
            panic!("an embedded picture must be an Art cover, got {cover:?}");
        };
        assert!(art_dir.join(&name).exists(), "the picture is stored");
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn given_no_embedded_art_and_a_download_when_a_cover_is_chosen_then_the_thumbnail_is_used() {
        let root = temp_root("cover-thumb");
        let art_dir = root.join("art");
        let downloads = root.join("downloads");
        let path = downloads.join("SM4tQcUt_mQ").join("SM4tQcUt_mQ.m4a");
        assert_eq!(
            cover_from(None, &path, &downloads, &art_dir),
            Some(Cover::Remote {
                url: "https://i.ytimg.com/vi/SM4tQcUt_mQ/hqdefault.jpg".to_string()
            })
        );
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn given_a_cover_when_serialised_then_the_window_reads_kind_and_its_field() {
        // The window switches on `kind` and reads `name` or `url`: the JSON is a contract
        // across the crate boundary, so a field rename has to fail here.
        let art = serde_json::to_string(&Cover::Art {
            name: "abc.img".to_string(),
        })
        .expect("a cover");
        assert_eq!(art, r#"{"kind":"art","name":"abc.img"}"#);
        let remote = serde_json::to_string(&Cover::Remote {
            url: "https://i.ytimg.com/vi/x/hqdefault.jpg".to_string(),
        })
        .expect("a cover");
        assert_eq!(
            remote,
            r#"{"kind":"remote","url":"https://i.ytimg.com/vi/x/hqdefault.jpg"}"#
        );
    }

    #[test]
    fn given_no_embedded_art_and_a_local_file_when_a_cover_is_chosen_then_there_is_none() {
        let root = temp_root("cover-none");
        let art_dir = root.join("art");
        let downloads = root.join("downloads");
        assert_eq!(
            cover_from(None, Path::new("/music/song.flac"), &downloads, &art_dir),
            None
        );
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn given_a_row_without_a_title_when_displayed_then_the_file_name_is_used() {
        let row = TrackRow {
            path: PathBuf::from("/music/song.mp3"),
            modified: 0,
            bytes: 0,
            name: "song.mp3".to_string(),
            title: None,
            artist: None,
            album: None,
            year: None,
            track_no: None,
            duration_secs: None,
            art: None,
        };
        assert_eq!(row.display_title(), "song.mp3");
    }
}
