//! The settings file: the folder the library reads, and the few preferences the window keeps.
//!
//! Stored as JSON at `<FLACIFY_HOME>/config.json`. A missing or unreadable file is not an
//! error, it is an app that has not been set up yet, which is the state the first-run
//! folder dialog exists to fix.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::setup::Paths;

/// Everything the app remembers between launches.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// The folder the library reads. Absent until the user picks one.
    pub music_folder: Option<PathBuf>,
    /// The track that was playing when the app last closed, for a resume.
    pub last_track: Option<PathBuf>,
    /// Output volume, 0.0 to 1.0.
    pub volume: f32,
    /// Window size in points, so a resized window stays resized.
    pub window: Option<Window>,
    /// The browser whose cookies yt-dlp should read, by yt-dlp's own name (`chrome`,
    /// `safari`, …). A name, never a cookie blob: yt-dlp re-reads the live browser store
    /// each run, so an expired sign-in is fixed by signing in again, not re-exporting.
    pub cookies_from_browser: Option<String>,
}

/// A window geometry, in points.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Window {
    pub width: f32,
    pub height: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            music_folder: None,
            last_track: None,
            volume: 1.0,
            window: None,
            cookies_from_browser: None,
        }
    }
}

impl Config {
    /// The config file for an install.
    pub fn path(paths: &Paths) -> PathBuf {
        paths.root().join("config.json")
    }

    /// The saved config, or the defaults when there is none or it cannot be read.
    ///
    /// A corrupt file is deliberately not an error: refusing to open the window over a
    /// settings file would be a worse failure than starting with defaults.
    pub fn load(paths: &Paths) -> Self {
        let path = Self::path(paths);
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Self::default();
        };
        serde_json::from_str(&text).unwrap_or_else(|error| {
            tracing::warn!(
                "{} is not valid JSON ({error}); starting from defaults",
                path.display()
            );
            Self::default()
        })
    }

    /// Write the config, creating the data directory if this is the first save.
    pub fn save(&self, paths: &Paths) -> Result<()> {
        let path = Self::path(paths);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let text = serde_json::to_string_pretty(self).context("encoding the config")?;
        std::fs::write(&path, text).with_context(|| format!("writing {}", path.display()))
    }

    /// Point the library at `folder` and save.
    pub fn set_music_folder(&mut self, paths: &Paths, folder: &Path) -> Result<()> {
        self.music_folder = Some(folder.to_path_buf());
        self.save(paths)
    }

    /// Remember (or clear) the browser yt-dlp reads cookies from, and save.
    pub fn set_cookies_from_browser(
        &mut self,
        paths: &Paths,
        browser: Option<String>,
    ) -> Result<()> {
        self.cookies_from_browser = browser
            .map(|name| name.trim().to_string())
            .filter(|name| !name.is_empty());
        self.save(paths)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("flacify-config-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("a temp root");
        root
    }

    #[test]
    fn given_no_file_when_loaded_then_the_defaults_have_no_folder() {
        let paths = Paths::at(temp_root("missing"));
        let config = Config::load(&paths);
        assert_eq!(config.music_folder, None);
        assert!((config.volume - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn given_a_saved_folder_when_loaded_again_then_it_is_remembered() {
        let paths = Paths::at(temp_root("roundtrip"));
        let mut config = Config::load(&paths);
        config
            .set_music_folder(&paths, Path::new("/music"))
            .expect("saving");
        assert_eq!(
            Config::load(&paths).music_folder,
            Some(PathBuf::from("/music"))
        );
    }

    #[test]
    fn given_a_browser_when_saved_and_loaded_then_it_is_remembered() {
        let paths = Paths::at(temp_root("cookies-roundtrip"));
        let mut config = Config::load(&paths);
        config
            .set_cookies_from_browser(&paths, Some("  chrome ".to_string()))
            .expect("saving");
        assert_eq!(
            Config::load(&paths).cookies_from_browser.as_deref(),
            Some("chrome")
        );
        config
            .set_cookies_from_browser(&paths, Some("   ".to_string()))
            .expect("clearing");
        assert_eq!(Config::load(&paths).cookies_from_browser, None);
    }

    #[test]
    fn given_a_corrupt_file_when_loaded_then_the_defaults_are_used() {
        let paths = Paths::at(temp_root("corrupt"));
        std::fs::write(Config::path(&paths), "{not json").expect("writing");
        assert_eq!(Config::load(&paths).music_folder, None);
    }
}
