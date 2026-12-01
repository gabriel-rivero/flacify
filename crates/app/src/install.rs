//! Provisioning without a window: run the plan and report progress through a channel.
//!
//! The `egui` bin drives `setup::ensure` from `first_run.rs` with its own screen. A webview
//! front end needs data, not a painter, so the same `Progress` callback becomes events it
//! can render. Both front ends keep their own screen; only this shape is shared.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::JoinHandle;

use crate::process::Cancel;
use crate::setup::{self, Paths, Progress};

/// One step of a plan, as a front end needs it.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// The plan's id, which is what `ensure` keys its saved state on.
    pub id: &'static str,
    pub label: &'static str,
    pub bytes: u64,
    /// False for a step an install can skip: yt-dlp is only needed for a URL.
    pub required: bool,
    /// Whether this step is already done, so the screen can say what is left.
    pub done: bool,
}

/// What an install reports while it runs.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// The plan and which steps are already done, before anything downloads.
    Planned(Vec<Step>),
    /// A step is running, and this much of it is on disk.
    Step {
        id: String,
        label: String,
        fraction: f32,
    },
    /// The install finished; the error is why it stopped.
    Done(Result<(), String>),
}

/// An install in progress: the events, and the token that stops it.
pub struct Running {
    events: Receiver<Event>,
    cancel: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Running {
    pub fn events(&self) -> &Receiver<Event> {
        &self.events
    }

    /// Stop the running child and the next step.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        // The plan outlives a closed window otherwise: it keeps downloading and nobody
        // reads the events.
        self.cancel();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The plan with its saved state applied, so a front end can show the work before it starts.
pub fn steps(paths: &Paths) -> Vec<Step> {
    steps_for(Some(paths), Request::Model)
}

/// The steps one request covers. `paths` is absent when the caller only wants the labels.
fn steps_for(paths: Option<&Paths>, what: Request) -> Vec<Step> {
    setup::plan()
        .into_iter()
        .filter(|step| what == Request::Model || step.id == setup::STEP_YTDLP)
        .map(|step| Step {
            id: step.id,
            label: step.label,
            bytes: step.bytes,
            required: step.required,
            done: paths.is_some_and(|paths| paths.is_step_done(step.id)),
        })
        .collect()
}

/// The bytes still to download, so the window can state the size before it starts.
pub fn remaining_bytes(paths: &Paths) -> u64 {
    steps(paths)
        .into_iter()
        .filter(|step| !step.done)
        .map(|step| step.bytes)
        .sum()
}

/// Whether a URL can be fetched: yt-dlp is on disk somewhere.
pub fn url_ready() -> bool {
    crate::youtube::find_ytdlp().is_some()
}

/// Which part of the plan to run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Request {
    /// Everything the model needs.
    Model,
    /// Only `yt-dlp`, so playing a URL costs 24 MB rather than the whole plan.
    Url,
}

impl Request {
    /// The plan's steps, filtered to this request.
    fn steps(self) -> Vec<Step> {
        steps_for(None, self)
    }
}

/// Run the plan, reporting through [`Running::events`].
pub fn run(paths: Paths, what: Request) -> Running {
    let (sender, events) = mpsc::channel();
    let _ = sender.send(Event::Planned(what.steps()));

    let cancel = Arc::new(AtomicBool::new(false));
    // `setup::ensure_cancellable` takes the engine's token, so one flag reaches both the
    // child it is running and the step after it.
    let token = Cancel::default();
    let stopper = Arc::clone(&cancel);
    let watched = token.clone();
    let watcher = std::thread::spawn(move || {
        while !stopper.load(Ordering::Relaxed) {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        watched.cancel();
    });

    let plan: Vec<(String, String)> = setup::plan()
        .into_iter()
        .map(|step| (step.id.to_string(), step.label.to_string()))
        .collect();
    let progress = Progress::new({
        let sender = sender.clone();
        move |id: &str, fraction: f32| {
            let label = plan
                .iter()
                .find(|(planned, _)| planned == id)
                .map(|(_, label)| label.clone())
                .unwrap_or_else(|| id.to_string());
            let _ = sender.send(Event::Step {
                id: id.to_string(),
                label,
                fraction,
            });
        }
    });

    let engine = token.clone();
    let thread = std::thread::spawn(move || {
        let result = match what {
            Request::Model => setup::ensure_cancellable(&paths, progress, &engine),
            Request::Url => setup::ensure_ytdlp(&paths, progress, &engine),
        }
        .map_err(|error| format!("{error:#}"));
        let _ = sender.send(Event::Done(result));
        // The watcher waits for a flag that will not flip once this is done.
        drop(watcher);
    });

    Running {
        events,
        cancel,
        thread: Some(thread),
    }
}
