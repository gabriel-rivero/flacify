//! The engine behind every surface: decode, analysis, the windowing pipeline, the queue and
//! the A/B switch, with no window attached.
//!
//! `main.rs` is the caller today. Nothing here knows about `egui`, so another front end can
//! be added without dragging the window toolkit into it.

pub mod ab;
pub mod alloc_counter;
pub mod batch;
pub mod browsers;
pub mod cache;
pub mod config;
pub mod decode;
pub mod device;
pub mod flac;
pub mod frontier;
pub mod install;
pub mod library;
pub mod limit;
pub mod live;
pub mod loudness;
pub mod player;
pub mod playlist;
pub mod process;
pub mod render;
pub mod render_status;
pub mod segments;
pub mod session;
pub mod setup;
pub mod sink;
pub mod source;
pub mod spectrum;
pub mod splice;
pub mod start;
pub mod wav;
pub mod waveform;
pub mod youtube;

pub use session::TrackInfo;
