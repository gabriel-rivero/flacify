//! What the window remembers between runs: the folder it opened, what has been played, and
//! the few view settings worth keeping.
//!
//! This is a small JSON file beside the cache, not a database. A missing, unreadable or
//! corrupt file is not an error: the window opens with defaults, which is what a first run
//! is, and a store that cannot be written costs a remembered folder rather than the app.
//! Nothing here is on a hot path; it is read once at startup and written when something
//! changes.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::setup::Paths;

/// How many recently played entries are kept. Old enough to cover a session's history,
/// short enough that the grid stays scannable.
pub const RECENTS_CAP: usize = 50;

/// The file name inside the app's home directory.
const STORE_FILE: &str = "library.json";

/// One thing that was played, for the "recently played" grid.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Played {
    /// The file path, or the URL for a remote track.
    pub source: String,
    /// The name to show, already resolved from tags or a download.
    pub title: String,
    #[serde(default)]
    pub artist: Option<String>,
    /// The video id or download directory name for a remote track; `None` for a local file.
    #[serde(default)]
    pub video_id: Option<String>,
    /// A thumbnail path the download wrote, when there is one.
    #[serde(default)]
    pub thumbnail: Option<String>,
    /// Unix seconds, for ordering. Newest first in the list.
    #[serde(default)]
    pub played_at: u64,
}

impl Played {
    /// The key two entries for the same track share, so a replay moves rather than doubles.
    fn key(&self) -> String {
        match &self.video_id {
            Some(id) => format!("url:{id}"),
            None => format!("path:{}", self.source),
        }
    }
}

/// Which content view the window was showing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum View {
    #[default]
    Library,
    Youtube,
}

/// Everything the window remembers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Store {
    /// The folder whose files the library lists.
    #[serde(default)]
    pub folder: Option<PathBuf>,
    /// Recently played, newest first.
    #[serde(default)]
    pub recents: Vec<Played>,
    /// The view to open on.
    #[serde(default)]
    pub view: View,
    /// The output volume, 0.0..=1.0. Kept so the player comes back at the level it was left.
    #[serde(default = "default_volume")]
    pub volume: f32,
    /// Whether playback was muted. `volume` is untouched so unmuting restores the level.
    #[serde(default)]
    pub muted: bool,
    /// Repeat mode, as the player's `Repeat` names it.
    #[serde(default)]
    pub repeat: String,
    /// Whether the queue is shuffled.
    #[serde(default)]
    pub shuffle: bool,
}

fn default_volume() -> f32 {
    1.0
}

impl Default for Store {
    fn default() -> Self {
        Store {
            folder: None,
            recents: Vec::new(),
            view: View::Library,
            // Full volume, not silence: a derived `Default` would give 0.0 for f32 and a
            // first run would open muted.
            volume: 1.0,
            muted: false,
            repeat: String::new(),
            shuffle: false,
        }
    }
}

impl Store {
    /// Where the file lives, beside the cache under the app's home directory.
    pub fn path(paths: &Paths) -> PathBuf {
        paths.root().join(STORE_FILE)
    }

    /// Read the store, or defaults when there is nothing usable there.
    ///
    /// A file that fails to parse is moved aside rather than deleted: it is small, and a
    /// bug report may want it. The move is best effort, so a read-only directory still
    /// opens the window.
    pub fn load(paths: &Paths) -> Store {
        let path = Self::path(paths);
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Store::default();
        };
        match serde_json::from_str::<Store>(&text) {
            Ok(mut store) => {
                store.volume = store.volume.clamp(0.0, 1.0);
                // A hand-edited or older file must not make the grid unbounded.
                store.recents.truncate(RECENTS_CAP);
                store
            }
            Err(error) => {
                tracing::warn!(path = %path.display(), %error, "unreadable store; using defaults");
                let _ = std::fs::rename(&path, path.with_extension("json.broken"));
                Store::default()
            }
        }
    }

    /// Write the store, best effort. A failed write costs a remembered folder, not the app.
    pub fn save(&self, paths: &Paths) {
        let path = Self::path(paths);
        if let Some(parent) = path.parent() {
            if std::fs::create_dir_all(parent).is_err() {
                return;
            }
        }
        match serde_json::to_string_pretty(self) {
            Ok(text) => {
                if let Err(error) = std::fs::write(&path, text) {
                    tracing::warn!(path = %path.display(), %error, "could not save the store");
                }
            }
            Err(error) => tracing::warn!(%error, "could not serialise the store"),
        }
    }

    /// Record a play at the front of the recents, moving an earlier entry for the same
    /// track rather than duplicating it.
    pub fn record(&mut self, played: Played) {
        let key = played.key();
        self.recents.retain(|entry| entry.key() != key);
        self.recents.insert(0, played);
        self.recents.truncate(RECENTS_CAP);
    }
}

/// The seconds since the Unix epoch, for stamping a play. A clock before 1970 reads as 0.
pub fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

/// Whether a path is inside the app's own downloads directory, so a caller can tell a fetched
/// track (a recent) from a library file.
#[allow(dead_code)]
pub fn is_download(path: &Path, downloads: &Path) -> bool {
    path.starts_with(downloads)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> Paths {
        let root = std::env::temp_dir().join(format!(
            "flacify-store-{name}-{}-{}",
            std::process::id(),
            now_secs()
        ));
        let _ = std::fs::remove_dir_all(&root);
        Paths::at(root)
    }

    fn played(source: &str) -> Played {
        Played {
            source: source.to_string(),
            title: source.to_string(),
            played_at: now_secs(),
            ..Played::default()
        }
    }

    #[test]
    fn given_a_fresh_home_when_loaded_then_the_defaults_are_what_a_first_run_expects() {
        let paths = temp("fresh");
        let store = Store::load(&paths);
        assert_eq!(store.folder, None);
        assert!(store.recents.is_empty());
        assert_eq!(store.view, View::Library);
        assert!((store.volume - 1.0).abs() < 1e-6);
        assert!(!store.muted);
        let _ = std::fs::remove_dir_all(paths.root());
    }

    #[test]
    fn given_a_store_when_saved_and_loaded_then_every_field_survives() {
        let paths = temp("roundtrip");
        let mut store = Store {
            folder: Some(PathBuf::from("/music")),
            view: View::Youtube,
            volume: 0.4,
            muted: true,
            repeat: "all".to_string(),
            shuffle: true,
            ..Store::default()
        };
        store.record(played("a.mp3"));
        store.save(&paths);
        let loaded = Store::load(&paths);
        assert_eq!(loaded, store);
        let _ = std::fs::remove_dir_all(paths.root());
    }

    #[test]
    fn given_a_replay_when_recorded_then_it_moves_to_the_front_without_duplicating() {
        let mut store = Store::default();
        store.record(played("a.mp3"));
        store.record(played("b.mp3"));
        store.record(played("a.mp3"));
        assert_eq!(store.recents.len(), 2);
        assert_eq!(store.recents[0].source, "a.mp3");
        assert_eq!(store.recents[1].source, "b.mp3");
    }

    #[test]
    fn given_more_plays_than_the_cap_when_recorded_then_the_oldest_falls_off() {
        let mut store = Store::default();
        for index in 0..(RECENTS_CAP + 10) {
            store.record(played(&format!("{index}.mp3")));
        }
        assert_eq!(store.recents.len(), RECENTS_CAP);
        assert_eq!(store.recents[0].source, format!("{}.mp3", RECENTS_CAP + 9));
    }

    #[test]
    fn given_a_remote_and_a_local_entry_with_the_same_name_then_they_are_kept_apart() {
        let mut store = Store::default();
        store.record(played("x"));
        store.record(Played {
            source: "https://youtu.be/x".to_string(),
            title: "x".to_string(),
            video_id: Some("x".to_string()),
            ..Played::default()
        });
        assert_eq!(
            store.recents.len(),
            2,
            "a URL and a path are different tracks"
        );
    }

    #[test]
    fn given_a_corrupt_store_when_loaded_then_defaults_come_back_and_the_bad_file_is_kept() {
        let paths = temp("corrupt");
        std::fs::create_dir_all(paths.root()).expect("a home");
        let path = Store::path(&paths);
        std::fs::write(&path, "{ this is not json").expect("a bad store");
        let store = Store::load(&paths);
        assert_eq!(store, Store::default());
        assert!(
            path.with_extension("json.broken").exists(),
            "kept for a report"
        );
        let _ = std::fs::remove_dir_all(paths.root());
    }

    #[test]
    fn given_an_out_of_range_volume_when_loaded_then_it_is_clamped() {
        let paths = temp("clamp");
        std::fs::create_dir_all(paths.root()).expect("a home");
        std::fs::write(Store::path(&paths), r#"{"volume": 7.5}"#).expect("a store");
        assert!((Store::load(&paths).volume - 1.0).abs() < 1e-6);
        std::fs::write(Store::path(&paths), r#"{"volume": -2.0}"#).expect("a store");
        assert!((Store::load(&paths).volume).abs() < 1e-6);
        let _ = std::fs::remove_dir_all(paths.root());
    }

    #[test]
    fn given_an_unknown_field_when_loaded_then_it_is_ignored_not_a_failure() {
        let paths = temp("unknown");
        std::fs::create_dir_all(paths.root()).expect("a home");
        std::fs::write(Store::path(&paths), r#"{"volume": 0.5, "future": true}"#).expect("a store");
        assert!((Store::load(&paths).volume - 0.5).abs() < 1e-6);
        let _ = std::fs::remove_dir_all(paths.root());
    }
}
