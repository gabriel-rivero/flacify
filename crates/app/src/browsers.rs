//! Which browsers on this machine have a profile to read cookies from.
//!
//! `available_in` is a directory check, not proof a cookie store is readable: Safari
//! still needs Full Disk Access and Chromium still wants a Keychain unlock, so the modal
//! says so rather than trusting `present`.

use std::path::{Path, PathBuf};

/// One browser yt-dlp knows, and where its profile lives on each platform.
///
/// The `name` is exactly what `yt-dlp --cookies-from-browser` accepts; the paths are
/// relative to the user's home/profile directory (`~`, or `%USERPROFILE%` on Windows).
struct Probe {
    name: &'static str,
    label: &'static str,
    macos: Option<&'static str>,
    windows: Option<&'static str>,
    linux: Option<&'static str>,
}

/// The browsers yt-dlp can read, in the order it names them.
const PROBES: &[Probe] = &[
    Probe {
        name: "brave",
        label: "Brave",
        macos: Some("Library/Application Support/BraveSoftware/Brave-Browser"),
        windows: Some("AppData/Local/BraveSoftware/Brave-Browser/User Data"),
        linux: Some(".config/BraveSoftware/Brave-Browser"),
    },
    Probe {
        name: "chrome",
        label: "Google Chrome",
        macos: Some("Library/Application Support/Google/Chrome"),
        windows: Some("AppData/Local/Google/Chrome/User Data"),
        linux: Some(".config/google-chrome"),
    },
    Probe {
        name: "chromium",
        label: "Chromium",
        macos: Some("Library/Application Support/Chromium"),
        windows: Some("AppData/Local/Chromium/User Data"),
        linux: Some(".config/chromium"),
    },
    Probe {
        name: "edge",
        label: "Microsoft Edge",
        macos: Some("Library/Application Support/Microsoft Edge"),
        windows: Some("AppData/Local/Microsoft/Edge/User Data"),
        linux: Some(".config/microsoft-edge"),
    },
    Probe {
        name: "firefox",
        label: "Firefox",
        macos: Some("Library/Application Support/Firefox"),
        windows: Some("AppData/Roaming/Mozilla/Firefox"),
        linux: Some(".mozilla/firefox"),
    },
    Probe {
        name: "opera",
        label: "Opera",
        macos: Some("Library/Application Support/com.operasoftware.Opera"),
        windows: Some("AppData/Local/Programs/Opera"),
        linux: Some(".config/opera"),
    },
    Probe {
        name: "safari",
        label: "Safari",
        macos: Some("Library/Containers/com.apple.Safari/Data/Library/Cookies"),
        windows: None,
        linux: None,
    },
    Probe {
        name: "vivaldi",
        label: "Vivaldi",
        macos: Some("Library/Application Support/Vivaldi"),
        windows: Some("AppData/Local/Vivaldi/User Data"),
        linux: Some(".config/vivaldi"),
    },
    Probe {
        name: "whale",
        label: "Whale",
        macos: Some("Library/Application Support/Naver/Whale"),
        windows: None,
        linux: None,
    },
];

/// The platforms whose profile layout `available_in` knows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Os {
    MacOs,
    Windows,
    Linux,
}

impl Probe {
    fn path(&self, os: Os) -> Option<&'static str> {
        match os {
            Os::MacOs => self.macos,
            Os::Windows => self.windows,
            Os::Linux => self.linux,
        }
    }
}

/// A browser and whether this machine has its profile.
#[derive(Clone, Debug, PartialEq)]
pub struct Browser {
    /// The name yt-dlp accepts for `--cookies-from-browser`.
    pub name: &'static str,
    /// A human label for the modal.
    pub label: &'static str,
    /// Whether its profile directory exists.
    pub present: bool,
}

/// Every browser yt-dlp knows, flagged by whether its profile exists on this machine.
pub fn available() -> Vec<Browser> {
    available_in(&home_dir(), current_os())
}

/// The browsers known for `os`, with `present` resolved against `home`.
///
/// Pure: the caller supplies the home directory and platform, so a test can lay out a
/// fake profile tree and assert the flags without touching the real machine.
pub fn available_in(home: &Path, os: Os) -> Vec<Browser> {
    PROBES
        .iter()
        .map(|probe| Browser {
            name: probe.name,
            label: probe.label,
            present: probe
                .path(os)
                .map(|relative| home.join(relative).is_dir())
                .unwrap_or(false),
        })
        .collect()
}

fn home_dir() -> PathBuf {
    let key = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    std::env::var_os(key)
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
        .unwrap_or_default()
}

fn current_os() -> Os {
    if cfg!(target_os = "macos") {
        Os::MacOs
    } else if cfg!(windows) {
        Os::Windows
    } else {
        Os::Linux
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_home(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("flacify-browsers-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temp home");
        dir
    }

    #[test]
    fn given_an_empty_home_when_probed_then_nothing_is_present() {
        for os in [Os::MacOs, Os::Windows, Os::Linux] {
            let home = temp_home("empty");
            let found = available_in(&home, os);
            assert_eq!(found.len(), PROBES.len());
            assert!(found.iter().all(|b| !b.present), "{os:?}");
            let _ = std::fs::remove_dir_all(&home);
        }
    }

    #[test]
    fn given_a_chrome_profile_when_probed_on_macos_then_only_chrome_is_present() {
        let home = temp_home("chrome-macos");
        std::fs::create_dir_all(home.join("Library/Application Support/Google/Chrome"))
            .expect("a profile");
        let found = available_in(&home, Os::MacOs);
        let present: Vec<_> = found.iter().filter(|b| b.present).map(|b| b.name).collect();
        assert_eq!(present, ["chrome"]);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn given_a_firefox_profile_when_probed_on_windows_then_firefox_is_present() {
        let home = temp_home("firefox-windows");
        std::fs::create_dir_all(home.join("AppData/Roaming/Mozilla/Firefox")).expect("a profile");
        let found = available_in(&home, Os::Windows);
        let present: Vec<_> = found.iter().filter(|b| b.present).map(|b| b.name).collect();
        assert_eq!(present, ["firefox"]);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn given_the_windows_or_linux_list_when_read_then_safari_is_never_offered() {
        // Safari exists only on macOS; offering it elsewhere would hand yt-dlp a browser
        // name that cannot resolve.
        for os in [Os::Windows, Os::Linux] {
            let home = temp_home("no-safari");
            let found = available_in(&home, os);
            let safari = found.iter().find(|b| b.name == "safari").expect("named");
            assert!(!safari.present, "{os:?} has no Safari");
            let _ = std::fs::remove_dir_all(&home);
        }
    }

    #[test]
    fn given_the_list_when_read_then_every_name_is_one_yt_dlp_accepts() {
        // The yt-dlp 2026.10.26 list, pinned so a typo cannot ship.
        let expected = [
            "brave", "chrome", "chromium", "edge", "firefox", "opera", "safari", "vivaldi", "whale",
        ];
        let names: Vec<_> = PROBES.iter().map(|p| p.name).collect();
        assert_eq!(names, expected);
    }
}
