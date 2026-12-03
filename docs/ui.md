# The app window

Status: current, 2026-12-03.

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

The search box carries a `radio` toggle while the YouTube grid is shown: with it ticked, a
clicked result opens that video's `start_radio` mix as the queue instead of the single
track. It is the packaged app's path to recommendations, since it has no URL box.

## The bridge

Commands (frontend calls the engine):

| command | does |
|---|---|
| `get_config` | the saved music folder |
| `set_music_folder` | remember a folder and scan it |
| `scan_library` | rescan the configured folder |
| `search` | library text to YouTube results, via yt-dlp |
| `youtube_home` | a browse surface |
| `cookie_browsers` | the browsers yt-dlp can read, and whether each is installed or chosen |
| `set_cookies_from_browser` | remember (or clear) the browser whose cookies a fetch reads |
| `probe_url` | one live request with a chosen browser, so the modal can say whether cookies work |
| `open_local`, `open_url` | build a queue and start playback; `open_url` takes a `radio` flag that seeds a mix from the video |
| `play`, `pause`, `seek` | the transport |
| `toggle` | the A/B switch, or set it explicitly |
| `state` | a poll fallback |
| `step` | next/prev: move the queue cursor and open what it lands on |
| `volume` | read or set the output gain, and persist it |
| `take_auto_advance` | whether a track ended and has not yet moved the queue |

Event (engine tells the window): `state`, at 10 Hz, carrying position, duration, playing,
which side is audible, whether the switch is available, and the engine's own error text.

The YouTube commands reject with a typed `{ kind, message }` (`bot_check`, `cookies_stale`,
`missing_tool`, `network`, `model`, `other`), so the window branches on the value rather than
matching stderr. A `missing_tool` opens the install modal; `bot_check` or `cookies_stale`
opens the cookie modal (`CookieModal.svelte`), which lists only the browsers found on the
machine, tests one with `probe_url`, and remembers it with `set_cookies_from_browser`.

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

## The now playing tab

A still cover above the two figures: the file's embedded artwork when it has one, else the
YouTube thumbnail its video id addresses (ADR-021). The engine resolves which
(`library::cover_for`) into one `Cover` in `PlayerState` when the playback is installed, so
the poll carries a decision rather than a disk read. Embedded art is served by name through
the `artwork` command; a thumbnail is a URL the window loads directly, which its CSP already
allows. Video is out of scope for now; ADR-021 records what a future session starts from.

Two figures, drawn on a canvas from numbers the engine already produces:

- **Waveform**: per-bar RMS of the whole track, from `waveform::for_playback`, with the
  render frontier marked and the unrendered part dimmed. The bars are scanned once when the
  playback is installed, not on every poll. Click to seek.
- **Spectrum**: both sides at the playhead, from `spectrum::analyse`, with the region above
  the cutoff shaded. On progressive playback the generated curve comes from the render
  frontier's window, so it appears as the renderer reaches the playhead. Below the cutoff
  the curves sit on top of each other; above it they part company. That is the product in
  one picture.

A click on a library row sets `state.loading` before the engine opens the file, so the row
and the transport answer at once; the open itself runs off the app lock, and a cold track
starts on the original while the renderer fills behind it.

Both poll at 5 Hz while a track plays. The audio callback never notifies anything, so the
window asks; the alternative would put a lock on the audio thread. Both commands run on the
async runtime rather than the main thread, so a poll cannot block the window's rendering.

## The install prompts

One modal, two requests: the model (5.9 GB over eight steps) and `yt-dlp` (24 MB, one
step). They are separate because they always were: `is_ready` ignores the URL tool, and a
local-only listener must never meet a prompt for it. A failed click opens the prompt and
then runs the click again, so finishing an install does what the click asked for.

## What is not here yet

System capture (`sink`). It is parked with no UI, and `flacify sink` still works from a
shell.
