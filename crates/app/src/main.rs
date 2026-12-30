//! `flacify`: set up the model, render a file, or play one with an A/B switch.
//!
//! The app is the whole product minus the model: decode, analysis, the windowing
//! pipeline, the buffer policy and the A/B switch are Rust. The model runs in a Python
//! sidecar the app installs and owns (ADR-010), and [`session`] keeps that sidecar alive
//! for the life of the app so a second file does not load it again.

pub use flacify::alloc_counter;

#[cfg(test)]
#[global_allocator]
static ALLOCATOR: alloc_counter::Counting = alloc_counter::Counting;

// The engine lives in the library half of the package so a second front end can call it.
// Re-exported here so the binary's own `crate::device`, `crate::session`, … still resolve.
pub use flacify::{
    ab, batch, browsers, cache, decode, device, flac, frontier, limit, live, loudness, player,
    playlist, process, render, render_status, segments, session, setup, sink, source, spectrum,
    splice, start, wav, waveform, youtube,
};

mod cli;
mod commands;
mod diagnose;
mod first_run;
mod ui;

use anyhow::Result;
use clap::Parser;

use crate::cli::{Cli, Command};

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_target(false)
        .init();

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
        Some(Command::Diagnose { out, probe }) => {
            let path = diagnose::run(out, probe)?;
            println!("wrote {}", path.display());
            Ok(())
        }
    }
}
