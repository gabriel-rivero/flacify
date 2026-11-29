//! `flacify`: set up the model, render a file, or play one with an A/B switch.
//!
//! The app is the whole product minus the model: decode, analysis, the windowing
//! pipeline, the buffer policy and the A/B switch are Rust. The model runs in a Python
//! sidecar the app installs and owns (ADR-010), and [`session`] keeps that sidecar alive
//! for the life of the app so a second file does not load it again.
//!
//! Built as a GUI binary on Windows so the player never opens behind a terminal (ADR-018);
//! [`platform::attach_parent_console`] gives the CLI a console back when one launched it.

#![cfg_attr(windows, windows_subsystem = "windows")]

mod ab;
mod batch;
mod cache;
mod cli;
mod commands;
mod decode;
mod device;
mod diagnose;
mod first_run;
mod flac;
mod frontier;
mod limit;
mod live;
mod loudness;
mod platform;
mod player;
mod playlist;
mod process;
mod render;
mod render_status;
mod scan;
mod segments;
mod session;
mod setup;
mod sink;
mod source;
mod spectrum;
mod splice;
mod store;
mod ui;
mod wav;
mod youtube;

use anyhow::Result;
use clap::Parser;
use tracing_subscriber::fmt::MakeWriter;

use crate::cli::{Cli, Command};

/// How large the GUI log may grow before a fresh launch truncates it.
const LOG_CAP_BYTES: u64 = 4 * 1024 * 1024;

/// A writer that appends to the GUI log, chosen when no console is attached.
///
/// The player is a windowed binary, so a launch from Explorer has no terminal and every
/// `tracing` event would be dropped. Writing them to `<FLACIFY_HOME>/flacify.log` is what
/// turns "it crashed" into a file a bug report can carry. It is hand-rolled because the
/// repo deliberately carries no `tracing-appender`.
#[derive(Clone)]
struct FileWriter(std::sync::Arc<std::sync::Mutex<std::fs::File>>);

impl std::io::Write for FileWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self.0.lock() {
            Ok(mut file) => file.write(buf),
            Err(_) => Ok(buf.len()),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self.0.lock() {
            Ok(mut file) => file.flush(),
            Err(_) => Ok(()),
        }
    }
}

impl<'a> MakeWriter<'a> for FileWriter {
    type Writer = FileWriter;

    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

/// Open the GUI log, truncating it first when it has grown past the cap. Best effort: a log
/// that cannot be opened must not stop the player from starting.
fn gui_log_writer() -> Option<FileWriter> {
    let paths = setup::Paths::discover().ok()?;
    let path = paths.log_file();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok()?;
    }
    let oversize = std::fs::metadata(&path)
        .map(|meta| meta.len() > LOG_CAP_BYTES)
        .unwrap_or(false);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(!oversize)
        .write(true)
        .truncate(oversize)
        .open(&path)
        .ok()?;
    Some(FileWriter(std::sync::Arc::new(std::sync::Mutex::new(file))))
}

fn main() -> Result<()> {
    // First, before anything can print: a GUI launch has no console, and the CLI needs the
    // launching terminal's console back (ADR-018).
    platform::attach_parent_console();

    let filter = tracing_subscriber::EnvFilter::from_default_env();
    let to_stderr =
        platform::has_console() || matches!(std::env::var("FLACIFY_LOG").as_deref(), Ok("stderr"));
    match (to_stderr, gui_log_writer()) {
        (true, _) => tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(false)
            .init(),
        (false, Some(writer)) => tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(false)
            .with_ansi(false)
            .with_writer(writer)
            .init(),
        // No console and nowhere to write: keep the app running rather than refuse to start.
        (false, None) => {}
    }

    match Cli::parse().command {
        None => commands::play::run_gui(),
        Some(Command::Setup { cuda }) => commands::setup::run(cuda),
        Some(Command::Probe { file, rtf }) => commands::probe::run(&file, rtf),
        Some(Command::Enhance { file, out, splice }) => commands::enhance::run(&file, out, splice),
        Some(Command::Play {
            file,
            smoke,
            splice,
            radio,
            single,
            live,
            window,
            rtf,
            watch,
            seek,
        }) => commands::play::run(commands::play::Request {
            file: file.as_deref(),
            smoke,
            splice,
            radio,
            single,
            live: if live {
                Some(commands::play::LiveOptions::parse(&window, rtf)?)
            } else {
                None
            },
            watch_secs: watch,
            seek_secs: seek,
        }),
        Some(Command::Devices) => commands::devices::run(),
        Some(Command::Sink {
            from,
            to,
            window,
            rtf,
            smoke,
            watch,
        }) => commands::sink::run(commands::sink::Request {
            from: &from,
            to: &to,
            live: commands::play::LiveOptions::parse(&window, rtf)?,
            smoke,
            watch_secs: watch,
        }),
        Some(Command::Batch { dir, dry_run }) => commands::batch::run(&dir, dry_run),
        Some(Command::Ab {
            file,
            trials,
            seed,
            export,
        }) => commands::ab::run(&file, trials, seed, export.as_deref()),
        Some(Command::Cache { evict, cap_gb }) => commands::cache::run(evict, cap_gb),
        Some(Command::Diagnose { out }) => {
            let path = diagnose::run(out)?;
            println!("wrote {}", path.display());
            Ok(())
        }
    }
}

/// Counts allocations on the calling thread. Exists so a test can pin the audio
/// callback's no-allocation guarantee instead of restating it in a comment.
#[cfg(test)]
mod alloc_counter {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        /// `Some(bytes)` while a measurement is armed on this thread.
        static ALLOCATED: Cell<Option<usize>> = const { Cell::new(None) };
    }

    pub struct Counting;

    // SAFETY: every method forwards to `System`, which is the allocator these tests would
    // otherwise use; the counter is bookkeeping that never touches the returned pointer.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            add(layout.size());
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            // A realloc moves the allocation, so count the new bytes rather than the
            // difference: only "did it allocate anything" is asked of this number.
            add(new_size);
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    fn add(bytes: usize) {
        // `try_with`: an allocation during thread teardown must not panic in the allocator.
        let _ = ALLOCATED.try_with(|count| {
            if let Some(total) = count.get() {
                count.set(Some(total + bytes));
            }
        });
    }

    /// The bytes `body` allocated on this thread, with its result.
    pub fn measure<T>(body: impl FnOnce() -> T) -> (T, usize) {
        ALLOCATED.with(|total| total.set(Some(0)));
        let value = body();
        let bytes = ALLOCATED.with(|total| total.replace(None)).unwrap_or(0);
        (value, bytes)
    }
}

#[cfg(test)]
#[global_allocator]
static ALLOCATOR: alloc_counter::Counting = alloc_counter::Counting;
