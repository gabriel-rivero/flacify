# The app window

Status: current, 2026-12-01.

What `Flacify.app` opens into, and how it talks to the engine. The engine itself is
[`architecture.md`](architecture.md); this page is the shell around it.

## Shape

```mermaid
flowchart LR
  subgraph shell["crates/desktop — Tauri 2 + Svelte 5"]
    sidebar["Sidebar<br/>YouTube · Local · Now playing"]
    content["Content<br/>track list · result grid"]
    search["Search box<br/>library + YouTube"]
    transport["Transport<br/>play · seek · A/B switch"]
  end

  subgraph engine["crates/app — the library"]
    library["library.rs<br/>folder index"]
    playlist["playlist.rs<br/>the queue"]
    youtube["youtube.rs<br/>search and browse"]
    session["session.rs<br/>one worker, one playback"]
    mixer["player.rs<br/>the mixer and the switch"]
  end

  device[["cpal output"]]

  sidebar --> content
  search --> youtube
  content --> library
  content --> playlist
  transport --> mixer
  library --> session
  playlist --> youtube
  session --> mixer
  mixer --> device
```

Arrows are calls. Nothing points back into the shell: the window polls or subscribes, and
the audio callback never notifies anything.

## Three regions

| region | holds |
|---|---|
| sidebar | the three views, the track count, and the folder action |
| content | the Local track list, the YouTube grid, or the now-playing view |
| transport | play/pause, the seek slider, and the A/B switch |

The window is resizable with a 900×600 minimum, which replaces the fixed 560×560 the
`egui` window used.

## The bridge

Commands (frontend calls the engine):

| command | does |
|---|---|
| `get_config` | the saved music folder |
| `set_music_folder` | remember a folder and scan it |
| `scan_library` | rescan the configured folder |
| `search` | library text to YouTube results, via yt-dlp |
| `youtube_home` | a browse surface |
| `open_local`, `open_url` | build a queue and start playback |
| `play`, `pause`, `seek` | the transport |
| `toggle` | the A/B switch, or set it explicitly |
| `state` | a poll fallback |

Event (engine tells the window): `state`, at 10 Hz, carrying position, duration, playing,
which side is audible, whether the switch is available, and the engine's own error text.

`state` is assembled from the same atomics the `egui` window reads
([`architecture.md`](architecture.md) §"Threads"), so the audio path is unchanged by the
second front end. The 10 Hz timer runs on its own thread, never on the callback.

## Rules the shell inherits

- **A control carries only its own state** (ADR-017). The switch shows which side is
  playing; readiness lives in its own surface. The shell reads `has_enhanced` and
  `blocked` from the engine rather than inferring them from a duration.
- **Never claim enhancement when the output is passthrough.** `blocked` is the engine's
  sentence, printed as given.
- **The window is not the truth.** Every value on screen comes from the engine; the shell
  holds no playback state of its own.

## What is not here yet

The spectrum and waveform canvases, the model install screen inside the app, and system
capture (`sink`). The first two are Phase F and G of the plan; `sink` is parked with no
UI, and `flacify sink` still works from a shell.
