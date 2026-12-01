//! The app shell: a library, a queue and the A/B switch in one window.
//!
//! The audio engine is the `flacify` library crate. This crate owns the window and the
//! bridge: every command reads or writes the same engine state the `egui` window reads, so
//! a second front end does not change the audio path.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use flacify::config::Config;
use flacify::library::{Index, ScanSummary, TrackRow};
use flacify::playlist::Queue;
use flacify::session::{Playback, Session};
use flacify::setup::Paths;
use flacify::youtube;
use serde::Serialize;
use tauri::{Emitter, State};

/// Everything the window can ask for, behind one lock.
///
/// The lock is held only while a command reads or replaces state. `PlayerState` is built
/// from atomics, so the poll below never blocks on it for long.
struct App {
    paths: Paths,
    session: Session,
    config: Config,
    index: Index,
    playback: Option<Playback>,
    queue: Option<Queue>,
    error: Option<String>,
}

impl App {
    fn new(paths: Paths) -> Result<Self> {
        let config = Config::load(&paths);
        let index = Index::load(&paths);
        Ok(Self {
            session: Session::new(&paths, false)?,
            config,
            index,
            paths,
            playback: None,
            queue: None,
            error: None,
        })
    }
}

/// One row the window draws. Everything is optional except the path and the name, because
/// a file with no tags still plays and still has to appear.
#[derive(Serialize)]
struct Track {
    path: String,
    title: String,
    artist: Option<String>,
    album: Option<String>,
    duration_secs: Option<f64>,
    /// The artwork's file name in the cache, to pass to `artwork`.
    art: Option<String>,
}

impl Track {
    fn of(row: &TrackRow) -> Self {
        Self {
            path: row.path.display().to_string(),
            title: row.display_title().to_string(),
            artist: row.artist.clone(),
            album: row.album.clone(),
            duration_secs: row.duration_secs,
            art: row.art.clone(),
        }
    }
}

/// A remote result: enough to render a tile and fetch it when it is clicked.
#[derive(Serialize)]
struct Remote {
    url: String,
    video_id: String,
    title: String,
    artist: Option<String>,
    duration_secs: Option<f64>,
    thumbnail: Option<String>,
}

impl From<&youtube::Listed> for Remote {
    fn from(listed: &youtube::Listed) -> Self {
        Self {
            url: listed.request.url.clone(),
            video_id: listed.request.video_id.clone(),
            title: listed
                .title
                .clone()
                .unwrap_or_else(|| listed.request.video_id.clone()),
            artist: listed.artist.clone(),
            duration_secs: listed.duration_secs,
            thumbnail: listed.thumbnail.clone(),
        }
    }
}

/// What the window polls, and what the `state` event carries.
#[derive(Serialize, Clone, Default)]
struct PlayerState {
    title: Option<String>,
    artist: Option<String>,
    position_secs: f64,
    duration_secs: f64,
    playing: bool,
    enhanced: bool,
    /// Whether the A/B switch can be used at all, which is a different question from
    /// which side is playing (ADR-017).
    has_enhanced: bool,
    /// Why the switch is unavailable, in the engine's words.
    blocked: Option<String>,
    error: Option<String>,
}

impl App {
    /// Read the engine into the shape the window draws.
    fn state(&self) -> PlayerState {
        let Some(playback) = &self.playback else {
            return PlayerState {
                error: self.error.clone(),
                ..PlayerState::default()
            };
        };
        let controls = &playback.engine.controls;
        let rate = playback.engine.device_rate.max(1);
        PlayerState {
            title: Some(
                playback
                    .info
                    .title
                    .clone()
                    .unwrap_or_else(|| playback.info.name.clone()),
            ),
            artist: playback.info.artist.clone(),
            position_secs: controls.position_secs(rate),
            duration_secs: controls.frames as f64 / f64::from(rate),
            playing: controls.is_playing(),
            enhanced: controls.is_enhanced(),
            has_enhanced: controls.has_enhanced(),
            blocked: controls.enhanced_blocked().map(str::to_string),
            error: self.error.clone(),
        }
    }

    /// Replace the current playback, stopping the previous renderer first.
    fn adopt(&mut self, path: &Path) -> Result<()> {
        if let Some(mut previous) = self.playback.take() {
            previous.cancel();
        }
        match self.session.open(path) {
            Ok(playback) => {
                playback.engine.controls.set_playing(true);
                self.playback = Some(playback);
                self.error = None;
                self.config.last_track = Some(path.to_path_buf());
                let _ = self.config.save(&self.paths);
                Ok(())
            }
            Err(error) => {
                self.error = Some(format!("{error:#}"));
                Err(error)
            }
        }
    }
}

/// The one handle the window and the emit thread share.
///
/// A newtype rather than `Arc<Mutex<App>>` directly: `manage` and `State` match on the
/// exact type, and the emit thread needs a clone of the same value.
#[derive(Clone)]
struct Shared(Arc<Mutex<App>>);

impl Shared {
    fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, App>> {
        self.0.lock()
    }
}

#[tauri::command]
fn get_config(app: State<Shared>) -> Result<ConfigView, String> {
    let app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    Ok(ConfigView {
        music_folder: app
            .config
            .music_folder
            .as_ref()
            .map(|p| p.display().to_string()),
    })
}

/// The settings the window reads at launch.
#[derive(Serialize)]
struct ConfigView {
    music_folder: Option<String>,
}

#[tauri::command]
fn set_music_folder(app: State<Shared>, folder: String) -> Result<ScanView, String> {
    let mut app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    let folder = PathBuf::from(folder);
    let paths = app.paths.clone();
    app.config
        .set_music_folder(&paths, &folder)
        .map_err(|error| format!("{error:#}"))?;
    let (index, summary) = Index::scan(&folder, &app.index, &app.paths);
    let _ = index.save(&app.paths);
    app.index = index;
    Ok(ScanView::of(&app.index, &summary))
}

#[tauri::command]
fn scan_library(app: State<Shared>) -> Result<ScanView, String> {
    let mut app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    let Some(root) = app.config.music_folder.clone() else {
        return Err("no music folder is set".to_string());
    };
    let (index, summary) = Index::scan(&root, &app.index, &app.paths);
    let _ = index.save(&app.paths);
    app.index = index;
    Ok(ScanView::of(&app.index, &summary))
}

/// What a scan produced, for the Local header.
#[derive(Serialize)]
struct ScanView {
    root: String,
    tracks: Vec<Track>,
    read: usize,
    kept: usize,
    problems: Vec<String>,
}

impl ScanView {
    fn of(index: &Index, summary: &ScanSummary) -> Self {
        Self {
            root: index.root.display().to_string(),
            tracks: index.tracks.iter().map(Track::of).collect(),
            read: summary.read,
            kept: summary.kept,
            problems: summary
                .problems
                .iter()
                .map(|problem| format!("{}: {}", problem.path.display(), problem.error))
                .collect(),
        }
    }
}

#[tauri::command]
async fn search(query: String) -> Result<Vec<Remote>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        youtube::search(&query, 20)
            .map(|listed| listed.iter().map(Remote::from).collect::<Vec<_>>())
            .map_err(|error| format!("{error:#}"))
    })
    .await
    .map_err(|error| error.to_string())?
}

/// The browse surfaces the home row offers, so one list defines what the window shows.
#[tauri::command]
fn youtube_surfaces() -> Vec<Surface> {
    youtube::BROWSE_SURFACES
        .iter()
        .map(|(label, _)| Surface {
            label: label.to_string(),
        })
        .collect()
}

#[derive(serde::Serialize)]
struct Surface {
    label: String,
}

#[tauri::command]
async fn youtube_home(label: Option<String>) -> Result<Vec<Remote>, String> {
    // The label names one entry of `BROWSE_SURFACES`; it is never a URL, so a caller
    // cannot turn the home row into a request for something else.
    let (name, query) = youtube::BROWSE_SURFACES
        .iter()
        .find(|(name, _)| match label.as_deref() {
            Some(wanted) => name.eq_ignore_ascii_case(wanted),
            None => true,
        })
        .map(|(name, query)| (*name, *query))
        .ok_or_else(|| format!("{} is not a browse surface", label.unwrap_or_default()))?;
    tauri::async_runtime::spawn_blocking(move || {
        youtube::browse(name, query, 24)
            .map(|listed| listed.iter().map(Remote::from).collect::<Vec<_>>())
            .map_err(|error| format!("{error:#}"))
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
fn open_local(app: State<Shared>, paths: Vec<String>, index: usize) -> Result<(), String> {
    let mut app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    let files: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    let downloads = app.paths.downloads_dir();
    let queue = Queue::from_local(&files, &downloads).map_err(|error| format!("{error:#}"))?;
    let target = queue
        .at(index)
        .map(|entry| entry.label().to_string())
        .unwrap_or_default();
    app.queue = Some(queue);
    let file = files
        .get(index)
        .ok_or_else(|| format!("no track at {index}"))?
        .clone();
    app.adopt(&file)
        .map_err(|error| format!("{error:#}"))
        .map(|()| {
            tracing::info!("playing {target}");
        })
}

/// A pasted URL: list it and fetch its audio before touching the shared state.
///
/// Both steps can take tens of seconds (a yt-dlp listing, then a download), so they run
/// outside the lock and on a blocking thread. Holding the lock across them would freeze
/// the transport and the state timer for the whole fetch.
#[tauri::command]
async fn open_url(app: State<'_, Shared>, url: String) -> Result<(), String> {
    let downloads = {
        let app = app
            .lock()
            .map_err(|_| "the app lock is poisoned".to_string())?;
        app.paths.downloads_dir()
    };
    let fetcher = app.clone();
    let (queue, resolved) = tauri::async_runtime::spawn_blocking(move || {
        let queue = Queue::from_url(&url, &downloads, false, false)?;
        let entry = queue
            .current()
            .ok_or_else(|| anyhow::anyhow!("that URL named no track"))?;
        let resolved = flacify::playlist::resolve(entry, &downloads, None)?;
        Ok::<_, anyhow::Error>((queue, resolved))
    })
    .await
    .map_err(|error| error.to_string())?
    .map_err(|error| format!("{error:#}"))?;

    let mut app = fetcher
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    app.queue = Some(queue);
    app.adopt(&resolved.path)
        .map_err(|error| format!("{error:#}"))
}

#[tauri::command]
fn play(app: State<Shared>) -> Result<(), String> {
    let app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    with_controls(&app, |controls| controls.set_playing(true))
}

#[tauri::command]
fn pause(app: State<Shared>) -> Result<(), String> {
    let app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    with_controls(&app, |controls| controls.set_playing(false))
}

#[tauri::command]
fn toggle(enabled: Option<bool>, app: State<Shared>) -> Result<(), String> {
    let app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    with_controls(&app, |controls| match enabled {
        Some(value) => {
            if controls.has_enhanced() {
                controls.use_enhanced.store(value, Ordering::Relaxed);
            }
        }
        None => controls.toggle(),
    })
}

#[tauri::command]
fn seek(app: State<Shared>, seconds: f64) -> Result<(), String> {
    let app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    let playback = app.playback.as_ref().ok_or("nothing is playing")?;
    let rate = playback.engine.device_rate.max(1);
    playback.engine.controls.seek_secs(seconds, rate);
    Ok(())
}

/// The artwork for one track, as a data URL.
///
/// Served through a command rather than the asset protocol because the library root is
/// `FLACIFY_HOME`, which a static scope cannot cover: the scope is resolved once from the
/// platform default, and a test home or a user override is outside it.
#[tauri::command]
fn artwork(app: State<Shared>, name: String) -> Result<String, String> {
    let app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    // Only a bare file name from our own index is served, never a path the window chose.
    if name.contains('/') || name.contains('\\') || name.contains("..") {
        return Err("not an artwork name".to_string());
    }
    let path = Index::art_dir(&app.paths).join(&name);
    let bytes = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mime = sniff_image(&bytes);
    use base64::Engine as _;
    let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Ok(format!("data:{mime};base64,{encoded}"))
}

/// The MIME type from the first bytes, because the cache stores the picture as it came.
fn sniff_image(bytes: &[u8]) -> &'static str {
    match bytes {
        [0xFF, 0xD8, ..] => "image/jpeg",
        [0x89, b'P', b'N', b'G', ..] => "image/png",
        [b'G', b'I', b'F', ..] => "image/gif",
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P', ..] => "image/webp",
        _ => "application/octet-stream",
    }
}

#[tauri::command]
fn state(app: State<Shared>) -> Result<PlayerState, String> {
    let app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    Ok(app.state())
}

/// Run one control action, or say why there is nothing to control.
fn with_controls<T>(
    app: &App,
    action: impl FnOnce(&flacify::player::Controls) -> T,
) -> Result<T, String> {
    let playback = app.playback.as_ref().ok_or("nothing is playing")?;
    Ok(action(&playback.engine.controls))
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_target(false)
        .init();

    let paths = match Paths::discover() {
        Ok(paths) => paths,
        Err(error) => {
            eprintln!("flacify: {error:#}");
            std::process::exit(1);
        }
    };
    // `--browse-test [surface]` runs the exact call the home row makes, so the browse path
    // can be proven where synthetic clicks never reach the webview.
    if std::env::args().nth(1).as_deref() == Some("--browse-test") {
        let wanted = std::env::args().nth(2);
        let surfaces = youtube_surfaces();
        println!(
            "surfaces: {:?}",
            surfaces.iter().map(|s| &s.label).collect::<Vec<_>>()
        );
        let label = wanted.unwrap_or_else(|| surfaces[0].label.clone());
        let listed = match tauri::async_runtime::block_on(youtube_home(Some(label.clone()))) {
            Ok(items) => items,
            Err(error) => {
                eprintln!("{label}: FAILED {error}");
                std::process::exit(1);
            }
        };
        println!("{label}: {} results", listed.len());
        for item in listed.iter().take(3) {
            println!(
                "  {:.60} | {:?}s | thumbnail={:?}",
                item.title, item.duration_secs, item.thumbnail
            );
        }
        return;
    }

    // `--self-test <file>` drives the same path a row click does, without the window. It
    // exists so the packaged binary can prove playback on a machine where synthetic clicks
    // never reach the webview.
    if let Some(file) = std::env::args()
        .nth(2)
        .filter(|_| std::env::args().nth(1).as_deref() == Some("--self-test"))
    {
        match App::new(paths) {
            Ok(mut app) => {
                println!("opening {file}");
                match app.adopt(Path::new(&file)) {
                    Ok(()) => {
                        let state = app.state();
                        println!("title={:?} artist={:?}", state.title, state.artist);
                        println!(
                            "position={:.2}s duration={:.2}s playing={}",
                            state.position_secs, state.duration_secs, state.playing
                        );
                        println!(
                            "has_enhanced={} enhanced={} blocked={:?}",
                            state.has_enhanced, state.enhanced, state.blocked
                        );
                        if let Some(playback) = &app.playback {
                            let controls = &playback.engine.controls;
                            std::thread::sleep(Duration::from_millis(1200));
                            println!(
                                "after 1.2s: position={:.2}s underruns={}",
                                controls.position_secs(playback.engine.device_rate),
                                controls.underrun_frames()
                            );
                        }
                        return;
                    }
                    Err(error) => {
                        eprintln!("FAILED: {error:#}");
                        std::process::exit(1);
                    }
                }
            }
            Err(error) => {
                eprintln!("{error:#}");
                std::process::exit(1);
            }
        }
    }

    let shared = match App::new(paths) {
        Ok(app) => Arc::new(Mutex::new(app)),
        Err(error) => {
            eprintln!("flacify: {error:#}");
            std::process::exit(1);
        }
    };

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Shared(shared.clone()))
        .setup(move |handle| {
            // Push the playhead to the window on a timer. This is the same read the `egui`
            // window does each frame: the audio callback never notifies anything.
            let handle = handle.handle().clone();
            let shared = shared.clone();
            std::thread::spawn(move || loop {
                std::thread::sleep(Duration::from_millis(100));
                if let Ok(app) = shared.lock() {
                    let _ = handle.emit("state", app.state());
                }
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_config,
            set_music_folder,
            scan_library,
            search,
            youtube_surfaces,
            youtube_home,
            open_local,
            open_url,
            play,
            pause,
            toggle,
            seek,
            state,
            artwork
        ])
        .run(tauri::generate_context!())
        .expect("the flacify window");
}
