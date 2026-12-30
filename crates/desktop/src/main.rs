//! The app shell: a library, a queue and the A/B switch in one window.
//!
//! The audio engine is the `flacify` library crate. This crate owns the window and the
//! bridge: every command reads or writes the same engine state the `egui` window reads, so
//! a second front end does not change the audio path.
//!
//! Built as a GUI program on Windows so a launch from Explorer or the Start menu is a window
//! and nothing else (ADR-022); [`attach_parent_console`] gives the `--*-test` diagnostics a
//! console back when a terminal ran them.

#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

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
    /// What the window is waiting for, so a long open is not silence.
    loading: Option<String>,
    /// The output gain, applied to each playback as it is installed.
    gain: f32,
    /// Set once the end of a track has moved the queue, so it happens once per track.
    auto_advanced: bool,
    /// The open in flight, so a second click can abandon it instead of leaving it running.
    opening: Option<Arc<AtomicBool>>,
    /// An install in progress, so a second request joins it instead of starting another.
    install: Option<flacify::install::Running>,
    /// A track to start on, from `FLACIFY_AUTOPLAY`, so the now-playing view can be
    /// reached on a machine where a synthetic click never gets through.
    autoplay: Option<PathBuf>,
    /// The waveform bars for the current playback, and the frames each covers, computed
    /// once when it is installed. The shape does not change while a track plays, and
    /// rescanning the whole track five times a second held the lock and blocked the window.
    waveform: (Vec<f32>, usize),
    /// When a streaming playback opened, while it is still waiting for the generated band
    /// to cover the prebuffer. `None` once playback may start (or has started).
    waiting_since: Option<Instant>,
}

impl App {
    fn new(paths: Paths) -> Result<Self> {
        let config = Config::load(&paths);
        let index = Index::load(&paths);
        let gain = config.volume.clamp(0.0, 2.0);
        Ok(Self {
            session: Session::new(&paths, false)?,
            config,
            index,
            paths,
            playback: None,
            queue: None,
            error: None,
            loading: None,
            gain,
            opening: None,
            auto_advanced: false,
            install: None,
            autoplay: std::env::var_os("FLACIFY_AUTOPLAY").map(PathBuf::from),
            waveform: (Vec::new(), 1),
            waiting_since: None,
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
    /// The output gain, 0.0 to 2.0.
    volume: f32,
    enhanced: bool,
    /// Whether the A/B switch can be used at all, which is a different question from
    /// which side is playing (ADR-017).
    has_enhanced: bool,
    /// Why the switch is unavailable, in the engine's words.
    blocked: Option<String>,
    error: Option<String>,
    /// What the window is waiting for, so a long open is not silence.
    loading: Option<String>,
    /// The output gain, applied to each playback as it is installed.
    gain: f32,
    /// Resolved when the file opened, so a poll clones it instead of reading tags.
    cover: Option<flacify::library::Cover>,
}

impl App {
    /// Read the engine into the shape the window draws.
    fn state(&self) -> PlayerState {
        let Some(playback) = &self.playback else {
            return PlayerState {
                error: self.error.clone(),
                loading: self.loading.clone(),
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
            volume: controls.gain(),
            enhanced: controls.is_enhanced(),
            has_enhanced: controls.has_enhanced(),
            blocked: controls.enhanced_blocked().map(str::to_string),
            error: self.error.clone(),
            loading: self.loading.clone(),
            gain: self.gain,
            cover: playback.info.cover.clone(),
        }
    }

    /// Stop the current renderer and take on a playback that is already open.
    ///
    /// The open itself happens off this lock (see [`App::spawn_open`]): it decodes, hashes
    /// and may render, and the window's state timer shares this mutex.
    ///
    /// A streaming playback does not start here: [`App::maybe_start`] lets it go once the
    /// generated side covers the prebuffer, the same rule the `egui` window uses
    /// (`flacify::start`). Everything else (a cache hit, a full-band file) starts at once.
    fn install(&mut self, playback: Playback, path: &Path) {
        self.auto_advanced = false;
        playback.engine.controls.set_gain(self.gain);
        if playback.frontier.is_some() {
            self.waiting_since = Some(Instant::now());
        } else {
            self.waiting_since = None;
            playback.engine.controls.set_playing(true);
        }
        // The waveform's shape is fixed for this playback, so scan it once here instead of
        // on every poll: on a long track that scan is the whole track, and the poll runs
        // while the transport and the state timer want the same lock.
        self.waveform = flacify::waveform::for_playback(
            playback.engine.controls.frames,
            playback.engine.device_channels,
            playback.engine.device_rate,
            &playback.engine.display_original,
            playback
                .segments
                .as_ref()
                .map(|view| view.peaks.as_slice())
                .unwrap_or(&[]),
        );
        self.playback = Some(playback);
        self.error = None;
        self.loading = None;
        self.config.last_track = Some(path.to_path_buf());
        let _ = self.config.save(&self.paths);
    }

    /// Start the streaming playback once the generated band covers the prebuffer.
    ///
    /// The rule is [`flacify::start::should_start`], the one the `egui` window follows: the
    /// first note is the generated one, a cold model load is waited out however long it
    /// takes, and only a loaded renderer that is genuinely behind gets the 30 s budget.
    /// Called from the state timer, so a window that only polls still starts.
    fn maybe_start(&mut self) {
        let Some(since) = self.waiting_since else {
            return;
        };
        let Some(playback) = &self.playback else {
            self.waiting_since = None;
            return;
        };
        let controls = &playback.engine.controls;
        // Someone pressed play, or the track ended: no wait pending any more.
        if controls.is_playing() {
            self.waiting_since = None;
            return;
        }
        let has_frontier = playback.frontier.is_some();
        let ready = playback
            .frontier
            .as_ref()
            .map_or(usize::MAX, |frontier| frontier.ready_frames());
        let render_stopped = playback
            .status
            .as_ref()
            .is_some_and(|status| status.is_done());
        let model_loading = flacify::start::model_is_loading(
            has_frontier,
            self.session.worker().is_loaded(),
            render_stopped,
        );
        let prebuffer = flacify::start::prebuffer_frames(playback.engine.device_rate);
        if flacify::start::should_start(
            ready,
            prebuffer,
            has_frontier,
            model_loading,
            since.elapsed().as_secs_f64(),
        ) {
            controls.set_playing(true);
            self.waiting_since = None;
        }
    }

    /// Open and take on a file, waiting here. For callers with nothing else to do: the
    /// start-up autoplay and the self-test hooks. A front end uses [`App::spawn_open`].
    fn adopt_blocking(&mut self, path: &Path) -> Result<()> {
        let receiver = self.spawn_open(path.to_path_buf());
        match receiver.recv() {
            Ok(Ok(playback)) => {
                self.install(playback, path);
                Ok(())
            }
            Ok(Err(error)) => Err(anyhow::anyhow!(error)),
            Err(_) => Err(anyhow::anyhow!("the opener stopped without answering")),
        }
    }

    /// Open a file the way a front end must: off the lock, with the wait announced.
    ///
    /// `Session` is cheap to clone and `open` only needs `&self`, so the work moves to a
    /// thread with a copy. The finished `Playback` comes back over a channel rather than as
    /// a `spawn_blocking` return value, because `cpal::Stream` is not `Send` on ALSA: the
    /// value is created on the worker and moved once by the same worker that will hand it
    /// to the UI thread.
    fn spawn_open(&mut self, path: PathBuf) -> Receiver<Result<Playback, String>> {
        if let Some(mut previous) = self.playback.take() {
            previous.cancel();
        }
        self.waiting_since = None;
        // A second click abandons the first open rather than racing it: the worker checks
        // this between the decode and the device, which is where the time goes.
        if let Some(previous) = self.opening.take() {
            previous.store(true, Ordering::Relaxed);
        }
        let abandoned = Arc::new(AtomicBool::new(false));
        self.opening = Some(Arc::clone(&abandoned));
        self.loading = Some(format!(
            "opening {}",
            path.file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default()
        ));
        self.error = None;
        let (sender, receiver) = std::sync::mpsc::channel();
        let session = self.session.clone();
        std::thread::spawn(move || {
            let result = session.open(&path).map_err(|error| format!("{error:#}"));
            // The receiver is gone when a newer click replaced this one; the open still
            // finished, and its playback is dropped here, which stops the device.
            let _ = sender.send(result);
            drop(abandoned);
        });
        receiver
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
        cookies_from_browser: app.config.cookies_from_browser.clone(),
    })
}

/// The settings the window reads at launch.
#[derive(Serialize)]
struct ConfigView {
    music_folder: Option<String>,
    cookies_from_browser: Option<String>,
}

/// A YouTube failure the window branches on: `kind` is a stable token, `message` is shown.
#[derive(Serialize)]
struct UrlError {
    kind: String,
    message: String,
}

impl UrlError {
    fn other(message: impl Into<String>) -> Self {
        Self {
            kind: "other".to_string(),
            message: message.into(),
        }
    }
}

impl From<anyhow::Error> for UrlError {
    fn from(error: anyhow::Error) -> Self {
        // A model that is not installed is not a yt-dlp problem, but it crosses the same
        // boundary, so it keeps its own kind for the install prompt.
        let kind = if format!("{error:#}").contains("model is not installed") {
            "model"
        } else {
            youtube::classify(&error).as_str()
        };
        Self {
            kind: kind.to_string(),
            message: format!("{error:#}"),
        }
    }
}

/// One selectable browser, whether it is installed, and whether it is the saved choice.
#[derive(Serialize)]
struct BrowserView {
    name: String,
    label: String,
    present: bool,
    configured: bool,
}

#[tauri::command]
fn cookie_browsers(app: State<Shared>) -> Result<Vec<BrowserView>, String> {
    let app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    let configured = app.config.cookies_from_browser.clone();
    Ok(flacify::browsers::available()
        .into_iter()
        .map(|browser| BrowserView {
            name: browser.name.to_string(),
            label: browser.label.to_string(),
            present: browser.present,
            configured: configured.as_deref() == Some(browser.name),
        })
        .collect())
}

#[tauri::command]
fn set_cookies_from_browser(app: State<Shared>, browser: Option<String>) -> Result<(), String> {
    let mut app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    let paths = app.paths.clone();
    app.config
        .set_cookies_from_browser(&paths, browser)
        .map_err(|error| format!("{error:#}"))
}

/// One live request with the chosen browser, so the modal can say whether cookies work.
#[tauri::command]
async fn probe_url(browser: Option<String>) -> Result<String, UrlError> {
    tauri::async_runtime::spawn_blocking(move || {
        youtube::probe(browser.as_deref(), None).map_err(UrlError::from)
    })
    .await
    .map_err(|error| UrlError::other(error.to_string()))?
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
async fn search(query: String) -> Result<Vec<Remote>, UrlError> {
    tauri::async_runtime::spawn_blocking(move || {
        youtube::search(&query, 20)
            .map(|listed| listed.iter().map(Remote::from).collect::<Vec<_>>())
            .map_err(UrlError::from)
    })
    .await
    .map_err(|error| UrlError::other(error.to_string()))?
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
async fn youtube_home(label: Option<String>) -> Result<Vec<Remote>, UrlError> {
    // The label names one entry of `BROWSE_SURFACES`; it is never a URL, so a caller
    // cannot turn the home row into a request for something else.
    let (name, query) = youtube::BROWSE_SURFACES
        .iter()
        .find(|(name, _)| match label.as_deref() {
            Some(wanted) => name.eq_ignore_ascii_case(wanted),
            None => true,
        })
        .map(|(name, query)| (*name, *query))
        .ok_or_else(|| {
            UrlError::other(format!(
                "{} is not a browse surface",
                label.unwrap_or_default()
            ))
        })?;
    tauri::async_runtime::spawn_blocking(move || {
        youtube::browse(name, query, 24)
            .map(|listed| listed.iter().map(Remote::from).collect::<Vec<_>>())
            .map_err(UrlError::from)
    })
    .await
    .map_err(|error| UrlError::other(error.to_string()))?
}

#[tauri::command]
async fn open_local(
    app: State<'_, Shared>,
    paths: Vec<String>,
    index: usize,
) -> Result<(), String> {
    // The queue and the click are taken under the lock, which is quick; the open is not.
    let (receiver, file, target) = {
        let mut app = app
            .lock()
            .map_err(|_| "the app lock is poisoned".to_string())?;
        let files: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
        let downloads = app.paths.downloads_dir();
        let mut queue =
            Queue::from_local(&files, &downloads).map_err(|error| format!("{error:#}"))?;
        // Clicking a row must move the cursor, or "next" starts from the top again.
        queue
            .set_cursor(index)
            .ok_or_else(|| format!("no track at {index}"))?;
        let target = queue
            .at(index)
            .map(|entry| entry.label().to_string())
            .unwrap_or_default();
        app.queue = Some(queue);
        let file = files
            .get(index)
            .ok_or_else(|| format!("no track at {index}"))?
            .clone();
        (app.spawn_open(file.clone()), file, target)
    };

    // Waited for off the lock, so the state timer keeps ticking and the window shows the
    // "opening" line while it waits.
    let result = tauri::async_runtime::spawn_blocking(move || receiver.recv())
        .await
        .map_err(|error| error.to_string())?;
    let playback = match result {
        Ok(Ok(playback)) => playback,
        Ok(Err(error)) => {
            if let Ok(mut app) = app.lock() {
                app.loading = None;
                app.error = Some(error.clone());
            }
            return Err(error);
        }
        Err(_) => {
            let message = "the opener stopped without answering".to_string();
            if let Ok(mut app) = app.lock() {
                app.loading = None;
                app.error = Some(message.clone());
            }
            return Err(message);
        }
    };
    {
        let mut app = app
            .lock()
            .map_err(|_| "the app lock is poisoned".to_string())?;
        app.install(playback, &file);
    }
    tracing::info!("playing {target}");
    Ok(())
}

/// A pasted URL: list it and fetch its audio before touching the shared state.
///
/// With `radio`, a video becomes its `start_radio` mix instead of the one track.
///
/// Both steps can take tens of seconds (a yt-dlp listing, then a download), so they run
/// outside the lock and on a blocking thread. Holding the lock across them would freeze
/// the transport and the state timer for the whole fetch.
#[tauri::command]
async fn open_url(app: State<'_, Shared>, url: String, radio: bool) -> Result<(), UrlError> {
    let downloads = {
        let app = app
            .lock()
            .map_err(|_| UrlError::other("the app lock is poisoned"))?;
        app.paths.downloads_dir()
    };
    let fetcher = app.clone();
    let (queue, resolved) = tauri::async_runtime::spawn_blocking(move || {
        let queue = Queue::from_url(&url, &downloads, radio, false)?;
        let entry = queue
            .current()
            .ok_or_else(|| anyhow::anyhow!("that URL named no track"))?;
        let resolved = flacify::playlist::resolve(entry, &downloads, None)?;
        Ok::<_, anyhow::Error>((queue, resolved))
    })
    .await
    .map_err(|error| UrlError::other(error.to_string()))?
    .map_err(UrlError::from)?;

    // Open before taking the lock, for the same reason `open_local` does: the decode and
    // any render happen here, and the state timer needs the mutex.
    let session = {
        let app = fetcher
            .lock()
            .map_err(|_| UrlError::other("the app lock is poisoned"))?;
        app.session.clone()
    };
    let path = resolved.path.clone();
    let playback = tauri::async_runtime::spawn_blocking(move || {
        session
            .open(&path)
            .map_err(|error| anyhow::anyhow!("{error:#}"))
    })
    .await
    .map_err(|error| UrlError::other(error.to_string()))?
    .map_err(UrlError::from)
    .inspect_err(|error| {
        if let Ok(mut app) = fetcher.lock() {
            app.error = Some(error.message.clone());
        }
    })?;

    let mut app = fetcher
        .lock()
        .map_err(|_| UrlError::other("the app lock is poisoned"))?;
    app.queue = Some(queue);
    app.install(playback, &resolved.path);
    Ok(())
}

#[tauri::command]
fn play(app: State<Shared>) -> Result<(), String> {
    let mut app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    // Pressing play is the listener's ask: the prebuffer wait ends here.
    app.waiting_since = None;
    with_controls(&app, |controls| controls.set_playing(true))
}

#[tauri::command]
fn pause(app: State<Shared>) -> Result<(), String> {
    let mut app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    app.waiting_since = None;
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

/// Whether a track ended and has not yet moved the queue.
///
/// The `egui` window does this in its frame loop (`auto_advance`, `ui.rs`); the app has no
/// frame loop, so the window polls this after each state event and calls `step` once.
#[tauri::command]
fn take_auto_advance(app: State<Shared>) -> Result<bool, String> {
    let mut app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    if app.auto_advanced {
        return Ok(false);
    }
    let ended = app
        .playback
        .as_ref()
        .is_some_and(|playback| playback.engine.controls.at_end());
    if ended {
        app.auto_advanced = true;
    }
    Ok(ended)
}

/// Move the queue: `next` forward, `prev` back, opening what it lands on.
///
/// The same shape the `egui` window uses (`next_track`/`previous_track`): move the cursor,
/// then begin the entry. Opening happens off the lock, as `open_local` does.
#[tauri::command]
async fn step(
    app: State<'_, Shared>,
    direction: String,
    handle: tauri::AppHandle,
) -> Result<(), String> {
    let (receiver, file, target) = {
        let mut app = app
            .lock()
            .map_err(|_| "the app lock is poisoned".to_string())?;
        let Some(queue) = app.queue.as_mut() else {
            return Err("nothing is queued".to_string());
        };
        let moved = match direction.as_str() {
            "next" => queue.advance(),
            "prev" => queue.rewind(),
            other => return Err(format!("{other} is not a direction")),
        };
        if !moved {
            return Ok(());
        }
        let entry = queue
            .current()
            .ok_or_else(|| "the queue moved onto nothing".to_string())?;
        let label = entry.label().to_string();
        let path = flacify::playlist::resolve(entry, queue.downloads(), None)
            .map_err(|error| format!("{error:#}"))?
            .path;
        (app.spawn_open(path.clone()), path, label)
    };
    let result = tauri::async_runtime::spawn_blocking(move || receiver.recv())
        .await
        .map_err(|error| error.to_string())?;
    match result {
        Ok(Ok(playback)) => {
            if let Ok(mut app) = app.lock() {
                app.install(playback, &file);
            }
            let _ = handle.emit("state", ());
            tracing::info!("playing {target}");
            Ok(())
        }
        Ok(Err(error)) => {
            if let Ok(mut app) = app.lock() {
                app.loading = None;
                app.error = Some(error.clone());
            }
            Err(error)
        }
        Err(_) => {
            let message = "the opener stopped without answering".to_string();
            if let Ok(mut app) = app.lock() {
                app.loading = None;
                app.error = Some(message.clone());
            }
            Err(message)
        }
    }
}

/// The output gain and its persistence, so a slider move outlives the window.
#[tauri::command]
fn volume(app: State<Shared>, level: Option<f32>) -> Result<f32, String> {
    let mut app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    if let Some(level) = level {
        let clamped = level.clamp(0.0, 2.0);
        if let Some(playback) = &app.playback {
            playback.engine.controls.set_gain(clamped);
        }
        app.gain = clamped;
        app.config.volume = clamped;
        let paths = app.paths.clone();
        let _ = app.config.save(&paths);
    }
    Ok(app.gain)
}

/// The whole track as per-bar RMS, plus where the render frontier is.
///
/// The bars are scanned once when a playback is installed (see [`App::install`]); this
/// just reads them back with the frontier, so a poll is cheap and does not need the
/// whole track.
#[tauri::command(async)]
fn waveform(app: State<Shared>) -> Result<Waveform, String> {
    let app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    let Some(playback) = &app.playback else {
        return Ok(Waveform::default());
    };
    let engine = &playback.engine;
    let (bars, bar_frames) = &app.waveform;
    let rate = engine.device_rate.max(1) as f64;
    let duration_secs = engine.controls.frames as f64 / rate;
    Ok(Waveform {
        bars: bars.clone(),
        bar_secs: *bar_frames as f64 / rate,
        duration_secs,
        // Where the renderer has reached, so the unrendered part can be dimmed. A
        // segmented playback has no frontier at all: every segment it reads is already
        // rendered, so the whole track is reached and nothing is dimmed. So does a
        // whole-track playback that holds its generated buffer, which is why
        // `has_enhanced` counts here as "already there".
        frontier_secs: playback
            .frontier
            .as_ref()
            .map(|frontier| frontier.ready_frames() as f64 / rate)
            .unwrap_or(
                if playback.segments.is_some() || engine.controls.has_enhanced() {
                    duration_secs
                } else {
                    0.0
                },
            ),
        has_enhanced: engine.controls.has_enhanced(),
    })
}

#[derive(Serialize, Default)]
struct Waveform {
    bars: Vec<f32>,
    bar_secs: f64,
    duration_secs: f64,
    frontier_secs: f64,
    has_enhanced: bool,
}

/// Both spectra at the playhead: what is playing, and what it is being compared with.
///
/// This is the picture that explains the product, so it reads the same two signals the
/// mixer does rather than a re-decode.
#[tauri::command(async)]
fn spectrum(app: State<Shared>) -> Result<Spectrum, String> {
    let app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    let Some(playback) = &app.playback else {
        return Ok(Spectrum::default());
    };
    let engine = &playback.engine;
    let centre = engine.controls.position_frames();
    let channels = engine.device_channels.max(1);
    let window = flacify::spectrum::WINDOW;

    // Three sources, because the playback paths hold audio differently: the whole-track
    // buffers when the track fits in memory, the render frontier while it is still being
    // generated, and the resident segment when it plays from a finished cache entry.
    let (plain, enhanced) = match (&playback.segments, engine.display_original.len()) {
        (Some(view), 0) => {
            let resident = view.reader.segment_at(centre).as_ref().cloned();
            match resident {
                Some(segment) => {
                    let start = centre
                        .saturating_sub(window / 2)
                        .min(segment.frames().saturating_sub(window));
                    let mut dry = Vec::with_capacity(window * channels);
                    let mut wet = Vec::with_capacity(window * channels);
                    for frame in 0..window {
                        for channel in 0..channels {
                            let offset = start + frame;
                            dry.push(segment.dry(offset, channel));
                            wet.push(segment.wet(offset, channel));
                        }
                    }
                    (
                        flacify::spectrum::analyse(&dry, channels, window / 2),
                        flacify::spectrum::analyse(&wet, channels, window / 2),
                    )
                }
                None => (None, None),
            }
        }
        (_, 0) => (None, None),
        _ => {
            let original = flacify::spectrum::analyse(&engine.display_original, channels, centre);
            let generated = match &engine.display_generated {
                Some(buffer) => flacify::spectrum::analyse(buffer, channels, centre),
                // Progressive playback holds no generated buffer: the audio that exists is
                // on the frontier, so take the window from there. This is the curve that
                // fills in as the renderer reaches the playhead.
                None => playback
                    .frontier
                    .as_ref()
                    .and_then(|frontier| frontier.stereo_window(centre, window))
                    .and_then(|frames| flacify::spectrum::analyse(&frames, 2, window / 2)),
            };
            (original, generated)
        }
    };

    let rate = engine.device_rate.max(1) as f64;
    Ok(Spectrum {
        cutoff_hz: playback.info.cutoff_hz,
        sample_rate: engine.device_rate,
        bins: plain.unwrap_or_default(),
        enhanced_bins: enhanced.unwrap_or_default(),
        window_hz: rate / 2.0,
        bin_hz: rate / window as f64,
    })
}

#[derive(Serialize, Default)]
struct Spectrum {
    /// dB per bin, the plain side.
    bins: Vec<f32>,
    /// dB per bin, the generated side, empty on a track with nothing generated.
    enhanced_bins: Vec<f32>,
    cutoff_hz: u32,
    sample_rate: u32,
    window_hz: f64,
    bin_hz: f64,
}

/// The track `FLACIFY_AUTOPLAY` names, so the window can start on it.
///
/// Absent in a normal launch; the window starts on the library, as it should.
#[tauri::command]
fn autoplay(app: State<Shared>) -> Result<Option<String>, String> {
    let mut app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    let Some(path) = app.autoplay.take() else {
        return Ok(None);
    };
    app.adopt_blocking(&path)
        .map_err(|error| format!("{error:#}"))?;
    Ok(Some(path.display().to_string()))
}

/// Whether a prompt should be open when the window starts.
///
/// Driven by `FLACIFY_PROMPT`, so the modal can be checked on a machine where a synthetic
/// click never reaches the webview. Absent that, the window opens quiet: a local-only user
/// must not meet a prompt for a tool only a URL needs.
#[tauri::command]
fn startup_prompt() -> Option<String> {
    match std::env::var("FLACIFY_PROMPT").ok()?.as_str() {
        "model" => Some("model".to_string()),
        "url" => Some("url".to_string()),
        _ => None,
    }
}

/// What one of the two install prompts would cost, before it starts.
#[derive(Serialize)]
struct InstallPlan {
    /// Which prompt this is: the model, or only the URL tool.
    request: &'static str,
    steps: Vec<InstallStep>,
    bytes: u64,
    /// Whether the prompt is needed at all, so the window only asks when it must.
    needed: bool,
}

#[derive(Serialize)]
struct InstallStep {
    label: String,
    bytes: u64,
    done: bool,
}

/// What the window needs to decide whether to show the modal and what to say on it.
#[tauri::command]
fn install_plan(app: State<Shared>, kind: String) -> Result<InstallPlan, String> {
    let app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    let request = match kind.as_str() {
        "model" => flacify::install::Request::Model,
        "url" => flacify::install::Request::Url,
        other => return Err(format!("{other} is not an install")),
    };
    let steps = flacify::install::steps(&app.paths)
        .into_iter()
        .filter(|step| {
            request == flacify::install::Request::Model || step.id == flacify::setup::STEP_YTDLP
        })
        .map(|step| InstallStep {
            label: step.label.to_string(),
            bytes: step.bytes,
            done: step.done,
        })
        .collect();
    let bytes = flacify::install::steps(&app.paths)
        .into_iter()
        .filter(|step| !step.done)
        .filter(|step| {
            request == flacify::install::Request::Model || step.id == flacify::setup::STEP_YTDLP
        })
        .map(|step| step.bytes)
        .sum();
    let needed = match request {
        flacify::install::Request::Model => !app.paths.is_ready(),
        flacify::install::Request::Url => !flacify::install::url_ready(),
    };
    Ok(InstallPlan {
        request: match request {
            flacify::install::Request::Model => "model",
            flacify::install::Request::Url => "url",
        },
        steps,
        bytes,
        needed,
    })
}

/// Start an install of the model or of `yt-dlp` alone.
///
/// Progress arrives as `install` events, not as a return value: a 6 GB download is a
/// stream, and the modal shows it.
#[tauri::command]
async fn install_start(
    app: State<'_, Shared>,
    handle: tauri::AppHandle,
    kind: String,
) -> Result<(), String> {
    let request = match kind.as_str() {
        "model" => flacify::install::Request::Model,
        "url" => flacify::install::Request::Url,
        other => return Err(format!("{other} is not an install")),
    };
    let paths = {
        let app = app
            .lock()
            .map_err(|_| "the app lock is poisoned".to_string())?;
        if app.install.is_some() {
            return Err("an install is already running".to_string());
        }
        app.paths.clone()
    };
    let running = flacify::install::run(paths, request);
    {
        let mut app = app
            .lock()
            .map_err(|_| "the app lock is poisoned".to_string())?;
        app.install = Some(running);
    }
    // Drain elsewhere: `recv` blocks until a step reports, so holding the lock across it
    // would freeze every command and the state timer for the whole download.
    let shared = (*app).clone();
    std::thread::spawn(move || {
        let events = {
            let mut app = match shared.lock() {
                Ok(app) => app,
                Err(_) => return,
            };
            match app
                .install
                .as_mut()
                .and_then(|running| running.take_events())
            {
                Some(events) => events,
                None => return,
            }
        };
        // The receiver outlives the lock: the sender keeps the channel alive, and a closed
        // channel is the installer having stopped.
        for event in events.iter() {
            let finished = matches!(event, flacify::install::Event::Done(_));
            let _ = handle.emit("install", InstallEvent::of(&event));
            if finished {
                if let Ok(mut app) = shared.lock() {
                    app.install = None;
                }
                return;
            }
        }
        if let Ok(mut app) = shared.lock() {
            app.install = None;
        }
    });
    Ok(())
}

/// One install event, in the shape the modal draws.
#[derive(Serialize, Clone)]
struct InstallEvent {
    kind: &'static str,
    id: Option<String>,
    label: Option<String>,
    fraction: Option<f32>,
    error: Option<String>,
}

impl InstallEvent {
    fn of(event: &flacify::install::Event) -> Self {
        match event {
            flacify::install::Event::Planned(_) => Self {
                kind: "planned",
                id: None,
                label: None,
                fraction: None,
                error: None,
            },
            flacify::install::Event::Step {
                id,
                label,
                fraction,
            } => Self {
                kind: "step",
                id: Some(id.clone()),
                label: Some(label.clone()),
                fraction: Some(*fraction),
                error: None,
            },
            flacify::install::Event::Done(result) => Self {
                kind: "done",
                id: None,
                label: None,
                fraction: None,
                error: result.as_ref().err().cloned(),
            },
        }
    }
}

/// Stop a running install.
#[tauri::command]
fn install_cancel(app: State<Shared>) -> Result<(), String> {
    let mut app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    if let Some(running) = app.install.take() {
        running.cancel();
    }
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
    let mut app = app
        .lock()
        .map_err(|_| "the app lock is poisoned".to_string())?;
    app.maybe_start();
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

/// Borrow the terminal's console when a terminal launched this GUI binary.
///
/// A release build on Windows is a GUI program, so Explorer and the Start menu no longer pair
/// the window with a console (ADR-022). The `--plan-test`, `--play-test`, `--self-test`,
/// `--wave-test` and `--browse-test` diagnostics are run from a terminal against the packaged
/// binary, so without this their `println!` output would go nowhere. A shell that redirected
/// stdout already owns a handle and is left alone, so `> out.txt` keeps writing the file.
#[cfg(all(windows, not(debug_assertions)))]
fn attach_parent_console() {
    use std::ffi::c_void;
    use std::io::Write as _;
    use std::os::windows::io::AsRawHandle;

    const ATTACH_PARENT_PROCESS: u32 = 0xFFFF_FFFF;
    // The std handle ids are negative, as the Windows headers spell them.
    const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;
    const STD_ERROR_HANDLE: u32 = -12i32 as u32;
    const INVALID_HANDLE_VALUE: isize = -1;

    #[link(name = "kernel32")]
    extern "system" {
        fn AttachConsole(process_id: u32) -> i32;
        fn GetStdHandle(which: u32) -> *mut c_void;
        fn SetStdHandle(which: u32, handle: *mut c_void) -> i32;
    }

    // SAFETY: these read and write per-process console handles; no pointer is dereferenced.
    let stdout = unsafe { GetStdHandle(STD_OUTPUT_HANDLE) };
    if !stdout.is_null() && stdout as isize != INVALID_HANDLE_VALUE {
        return;
    }
    if unsafe { AttachConsole(ATTACH_PARENT_PROCESS) } == 0 {
        return;
    }
    for which in [STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
        let Ok(file) = std::fs::OpenOptions::new().write(true).open("CONOUT$") else {
            continue;
        };
        // SAFETY: the handle comes from a live file this loop owns, and the console device
        // keeps it valid after the wrapper is forgotten.
        unsafe { SetStdHandle(which, file.as_raw_handle() as *mut c_void) };
        // Dropping the wrapper would close the handle the process now writes through.
        std::mem::forget(file);
    }
    let _ = std::io::stdout().flush();
}

/// Unix always has a stdout, and a debug build keeps the console subsystem: nothing to do.
#[cfg(not(all(windows, not(debug_assertions))))]
fn attach_parent_console() {}

fn main() {
    attach_parent_console();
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
    // `--plan-test` prints what each install prompt would show, from the library the modal
    // calls, so the sizes and the done/needed flags are checkable without a click.
    // `--play-test <file>` prints the state timeline a click produces: the opening line,
    // then the first position, then the render arriving. This is how a packaged build is
    // proven on a machine where synthetic clicks never reach the webview.
    if let Some(file) = std::env::args()
        .nth(2)
        .filter(|_| std::env::args().nth(1).as_deref() == Some("--play-test"))
    {
        let mut app = App::new(paths).expect("an app");
        let started = std::time::Instant::now();
        let receiver = app.spawn_open(PathBuf::from(&file));
        println!(
            "t+{:.2}s loading={:?}",
            started.elapsed().as_secs_f64(),
            app.loading
        );
        let playback = match receiver.recv() {
            Ok(Ok(playback)) => playback,
            Ok(Err(error)) => {
                println!("t+{:.2}s FAILED {error}", started.elapsed().as_secs_f64());
                return;
            }
            Err(_) => return,
        };
        println!("t+{:.2}s opened", started.elapsed().as_secs_f64());
        app.install(playback, Path::new(&file));
        let mut first = None;
        for _ in 0..600 {
            std::thread::sleep(Duration::from_millis(100));
            app.maybe_start();
            let state = app.state();
            if first.is_none() && state.position_secs > 0.0 {
                first = Some(state.position_secs);
                println!(
                    "t+{:.2}s first position {:.2}s title={:?}",
                    started.elapsed().as_secs_f64(),
                    state.position_secs,
                    state.title
                );
                break;
            }
        }
        if first.is_none() {
            println!("t+{:.2}s never played", started.elapsed().as_secs_f64());
        }
        let done = app
            .playback
            .as_ref()
            .and_then(|p| p.status.as_ref())
            .map(|s| s.is_done());
        println!(
            "t+{:.2}s render_done={:?} enhanced={}",
            started.elapsed().as_secs_f64(),
            done,
            app.state().enhanced
        );
        return;
    }

    // `--wave-test <file>` opens a file and prints the two figures the now-playing tab
    // draws, so the plot data can be checked without a screenshot.
    if let Some(file) = std::env::args()
        .nth(2)
        .filter(|_| std::env::args().nth(1).as_deref() == Some("--wave-test"))
    {
        let mut app = App::new(paths).expect("an app");
        app.adopt_blocking(Path::new(&file))
            .expect("opening the file");
        std::thread::sleep(Duration::from_millis(800));
        println!(
            "segmented={}",
            app.playback.as_ref().is_some_and(|p| p.segments.is_some())
        );
        if let Some(playback) = &app.playback {
            let peaks = playback
                .segments
                .as_ref()
                .map(|s| s.peaks.len())
                .unwrap_or(0);
            println!(
                "peaks={peaks} display_original={}",
                playback.engine.display_original.len()
            );
            let (bars, _) = flacify::waveform::for_playback(
                playback.engine.controls.frames,
                playback.engine.device_channels,
                playback.engine.device_rate,
                &playback.engine.display_original,
                playback
                    .segments
                    .as_ref()
                    .map(|s| s.peaks.as_slice())
                    .unwrap_or(&[]),
            );
            println!("bars={} first={:?}", bars.len(), bars.first());
        }
        return;
    }

    if std::env::args().nth(1).as_deref() == Some("--plan-test") {
        let steps = flacify::install::steps(&paths);
        println!("model install needed: {}", !paths.is_ready());
        for step in &steps {
            println!(
                "  {:<28} {:>12} bytes{}",
                step.label,
                step.bytes,
                if step.done { "  (done)" } else { "" }
            );
        }
        let remaining: u64 = steps
            .iter()
            .filter(|step| !step.done)
            .map(|step| step.bytes)
            .sum();
        println!("  to download: {remaining} bytes");
        println!("url install needed: {}", !flacify::install::url_ready());
        for step in steps
            .iter()
            .filter(|step| step.id == flacify::setup::STEP_YTDLP)
        {
            println!(
                "  {:<28} {:>12} bytes{}",
                step.label,
                step.bytes,
                if step.done { "  (done)" } else { "" }
            );
        }
        return;
    }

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
                eprintln!("{label}: FAILED {}", error.message);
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
                match app.adopt_blocking(Path::new(&file)) {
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
                                "after 1.2s: position={:.2}s enhanced={} underruns={}",
                                controls.position_secs(playback.engine.device_rate),
                                controls.is_enhanced(),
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
                if let Ok(mut app) = shared.lock() {
                    app.maybe_start();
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
            cookie_browsers,
            set_cookies_from_browser,
            probe_url,
            open_local,
            open_url,
            play,
            pause,
            toggle,
            seek,
            state,
            artwork,
            startup_prompt,
            take_auto_advance,
            step,
            volume,
            autoplay,
            waveform,
            spectrum,
            install_plan,
            install_start,
            install_cancel
        ])
        .run(tauri::generate_context!())
        .expect("the flacify window");
}
