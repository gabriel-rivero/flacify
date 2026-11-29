# Decisions

Status: current, 2026-11-29. One page per decision: context, decision, consequences.
Reopen a decision by adding a superseding ADR, not by editing the old one.

**ADR-009 is unresolved.** No record of what it was meant to decide exists in this repo
or in its history: the number was never used, and `git log -S ADR-009` finds no commit
that added or removed one. Nobody has been able to say what it was. It stays a gap
rather than being renumbered, because sixteen cross-references across the code, the
README and these pages name the numbers after it. `tools/check_docs.py` accepts the gap
as long as this paragraph is here.

---

## ADR-001 — Render ahead first, bound the buffer later

**Status:** accepted (reversible)
**Context:** The PoC streams in real time and measures RTF 0.37 on an RTX 4060 Ti.
The plan assumed the player must upscale in lockstep with playback, and asked how
many seconds of buffer a song needs.

For a local file the producer is not rate-limited: the decoder can hand over 5.12 s
instantly, so the renderer produces audio as fast as the GPU allows. Waiting for
wall-clock time to pass before rendering is added latency with no benefit. The
required buffer is set by jitter, not by song length, and for `RTF > 1` no buffer
size saves a whole track — it can only cover `T(r−1)/r` of it.

**Decision:** v0.1–v0.3 use render-ahead with a 30 s cap and backpressure. The
bounded real-time queue (the PoC's mode) arrives in v0.4 as a policy on the same
pipeline, for live capture and the system sink.

**Consequences:** Faster first audio than streaming, free seek, no dropout class of
bug in the MVP. Memory cost 11.5 MB. The "real-time" constraint is deferred but not
dropped; the code path is shared, so it stays honest.

---

## ADR-002 — ONNX Runtime as the inference backend

**Status:** **reopened** by its own spike (2026-11-12). The numeric half passed, the
throughput half failed on every configuration tried.
**Context:** The PoC needs Python, torch, librosa, scipy and 3.3 GB of weights. A
player that installs its own dependencies cannot ship that.

**Decision (as written before the spike):** export one static-shape ONNX graph and run
it through `ort`, with CoreML EP on macOS and DirectML/CUDA on Windows and Linux.
Alternative runtimes are measured in the same spike (candle + Metal, MLX) and this ADR
is rewritten with the numbers.

**Consequences:** No Python at runtime; ~40 MB dylib instead of ~7 GB. New risk: EP
coverage and per-node CPU fallback. The export becomes a build artifact that must be
verified numerically, not just executed.

**Outcome of the spike (M5 Max, 2026-11-12, numbers in `measurements.md`):**

| criterion | target | measured |
|---|---|---|
| ONNX vs PyTorch, per window | ≤ −40 dB | **−74.07 dB** on the export fixture, **−47.78 dB** worst of four tracks: pass |
| sustained RTF | ≤ 1.5 | 21.5 (CPU EP), 31.1 (CoreML fp32), 21.7 (CoreML fp16), 15.2 (CoreML fp16 MLProgram): **fail** |
| same weights under PyTorch/Metal | — | RTF **0.51**: the hardware is not the problem |

The graph is numerically sound and executable, which was the export question. What fails
is ONNX Runtime itself on this hardware: it is 30 to 60x slower than PyTorch, and the
CoreML EP largely falls back to CPU. The decision therefore stands open: either ONNX
Runtime is dropped for a runtime that can reach Metal (libtorch via `tch`, candle, MLX),
or the graph is split so the heavy convolutions are not interleaved with the ops CoreML
refuses. Backlog E1-4 to E1-6 carry the options; v0.0 does not pass until one of them
does.

---

## ADR-003 — FLAC is the cache format, not the promise

**Status:** accepted
**Context:** "Upscale MP3 to FLAC" reads as "convert lossy to lossless", which is
impossible and is the first thing a knowledgeable listener will attack.

**Decision:** the product claim is bandwidth extension; FLAC is the lossless container
for the generated 48 kHz signal, used for the render cache and explicit exports. The
player itself plays PCM.

**Consequences:** the pitch survives contact with an audiophile. The UI never says
"lossless" next to a lossy source. The cache gets a format that is seekable,
transparent and roughly half the size of raw float.

---

## ADR-004 — Rust runs the app, Python stays in `tools/`

**Status:** accepted
**Context:** Rust buys a single binary, fine-grained audio control and safe DSP. The
model ecosystem, the export path and the quality metrics are Python.

**Decision:** Rust owns decode, DSP, playback, cache and UI. Python owns ONNX export,
golden fixtures and eval reports. The boundary is files and JSON, never a subprocess
at runtime.

**Consequences:** no Python in the shipped binary; the eval harness is never
blocked on Rust progress; the export environment gets pinned in a container because
torch drifts.

---

## ADR-005 — `egui` for the UI

**Status:** proposed
**Context:** The look is a compact Winamp-style player with a spectrum analyser.
Options: `egui` (immediate mode, custom-painted, single binary), `iced` (retained,
nicer for complex apps), Tauri (web UI, best aesthetics, webview dependency).

**Decision:** `egui`. It renders a bitmap-style skin easily, ships as one binary, and
has no JS toolchain. Winamp `.wsz` skin support is a v2 easter egg, not a requirement.

**Consequences:** custom chrome and hand-painted widgets cost more than a web UI;
accessibility is weaker; the spectrum and waveform are straightforward with
`egui_plot` or a custom painter.

---

## ADR-006 — Noise is a graph input, seeded deterministically

**Status:** accepted
**Context:** the one-step sampler starts from `torch.randn`, so every render is a
different take. Caches, bug reports and blind A/B all need the same audio twice.

**Decision:** the exported graph takes the initial noise as a tensor. Rust generates
it from `blake3(file_id ‖ window_index ‖ pipeline_version)` and passes it in. "Re-roll"
is an explicit action with a new seed.

**Consequences:** reproducible renders, stable cache keys, replayable bug reports, and
a free future feature (multiple variants of the same window). The seed policy becomes
part of the cache key, so a change invalidates the cache.

---

## ADR-007 — A/B alignment by fixed-depth backpressure

**Status:** accepted
**Context:** the toggle is the product, so a desynced A/B is a lie. The enhanced
branch is ready `D` samples ahead of playback; the original must be delayed by the
same `D` for the switch to be sample-locked.

**Decision:** backpressure the renderer to a fixed queue depth (`cap`), so `D` is
constant, and crossfade between two taps that read the same sample index. If the queue
cannot sustain `cap`, disable A/B with a reason instead of drifting.

**Consequences:** instant, click-free, phase-aligned comparison; no timestamp
arithmetic, no resampler drift. The cost is that a slow GPU temporarily loses the
feature, which is the correct failure.

---

## ADR-008 — Do not bundle the weights

**Status:** accepted
**Context:** `FlashSR_Inference` has no LICENSE file and the weights dataset states no
terms. Redistribution is not granted by default.

**Decision:** the installer ships code only; the model is downloaded from the upstream
host at first run, checksum-verified, with attribution and a licence screen. An issue
is opened upstream asking for explicit terms before v1.0.

**Consequences:** the installer stays small and legally clean; first run needs a
2 GB download, so resume and a mirror are load-bearing. If the upstream answer is
non-commercial, that decision propagates to the whole product.

---

## ADR-010 — The prototype runs the model in a Python sidecar

**Status:** accepted for the prototype, with an exit criterion. Supersedes the ONNX
Runtime commitment in ADR-002 *for v0.0 only*.
**Context:** ADR-002's spike measured the exported graph at RTF 15.2 to 31.1 on every
ONNX Runtime configuration, against 0.51 for the same weights under PyTorch on Metal
(`measurements.md`). The model is fast enough; no runtime we can reach from Rust is.
Waiting for that to be fixed means not having a product to evaluate.

**Decision:** the Rust app stays the app. The model runs in a Python 3.12 process that
the app installs and owns: `uv` fetches the interpreter into the app data directory,
pip installs pinned wheels, the weights download from upstream, and the app spawns a
worker that serves one window per request over a binary pipe (`tools/worker.py`).
Rust keeps everything else: decode, preprocessing, windowing, the seed schedule, the
buffer policy and the A/B alignment.

**Consequences:**

- **First run downloads about 6 GB** (interpreter and wheels ~2.5 GB, weights 3.3 GB).
  That is a product-visible number and the setup screen has to say it before it starts.
- **"No Python at runtime" becomes a v1 requirement, not a prototype requirement.**
  The sidecar is never part of a signed build; it is scaffolding with a deadline.
- The `Model` trait does not change, so the rest of the Rust code cannot tell the
  difference, and swapping the backend later is a single implementation.
- Measured on M5 Max: RTF 0.543 through the pipe, 2 ms of IPC per window, output
  bit-identical to the in-process Metal reference.

**Exit criterion:** a Rust-native backend that reaches Metal at RTF ≤ 1.5 (or an ONNX
path that closes the 30x gap) replaces this before any user-facing release. Until then
the sidecar carries the prototype and no claim in `vision.md` depends on it.

---

## ADR-011 — The prototype plays from pre-rendered buffers

**Status:** **superseded by ADR-012** (2026-11-13). Kept for the reasoning: it was the
right trade to get a player working in a day, and the wrong one to keep.
**Context:** ADR-001 chose render-ahead with a bounded queue, which is still the right
shape for v0.4. But at RTF 0.54 a whole track renders faster than it plays, and a
streaming queue means shared mutable buffers handed to an audio callback under a lock
we are not allowed to take. The first playable build needs the toggle to be right, not
the scheduler.

**Decision:** `play` decodes, analyses and renders the whole track, then plays from two
immutable buffers of the same length. The A/B switch mixes between them at one shared
position with an 8 ms ramp. Controls are atomics; the callback only reads, never blocks,
never allocates.

**Consequences:** sample-locked A/B is a property of the data structure, not of a
synchronisation protocol, and it is testable without a device (six mixer tests). Memory
is 2 × 4 bytes × frames per channel (about 140 MB for a 3-minute track) and the user
waits for the render before pressing play — 95 s for 3 minutes. Both are acceptable for
a prototype and neither is acceptable at v0.2: the queue in ADR-001 replaces this, and
the mixer, the controls and the ramp survive the change unchanged.

---

## ADR-012 — Start on the original, promote to enhanced as the frontier arrives

**Status:** accepted, v0.2.
**Context:** ADR-011 plays from two completed buffers, which means the device opens only
after a whole render: 95 s for a three-minute track at RTF 0.54, measured at 19.5 s for a
5 s clip and 32 s for 30 s. The renderer is 1.84x realtime, so the wait buys nothing that
time would not have bought anyway. The cache hides it only from the second play onward.

**Decision:** playback starts as soon as the file is decoded and the device is open, on the
original signal. The renderer runs ahead into a frontier; the mixer ramps to the enhanced
signal once the frontier passes the playhead, and the A/B control reports which side is
live and whether generated audio exists at the current position. A cache hit skips the
renderer: both signals are complete at once.

**Outcome (measured 2026-11-13).** "Start on the original, promote when it catches up"
does not survive contact with the numbers. Through the pipeline the renderer runs at
**1.28x** realtime, not the worker's 1.84x, and the model load costs **8 s**. Starting
playback at t=0 therefore puts the frontier 8 s behind, and at +0.28 s per second of
playback it never catches up inside a track. Measured: 28 s of frontier against a 30 s
playhead after 30 s.

The decision stands, with one change: **playback waits for two seconds of frontier** and
then starts already enhanced. Measured: 12.6 s to first audio cold (8 s load + the first
window), 0.17 s on a cache hit, toggle live from the first note. The automatic promotion
stays for the case where a slow machine reaches the patience budget first and starts on
the original anyway. The remaining 8 s is the model load; a resident worker (started by
the app, not by each play) removes it from later files, which is ADR-013.

**Consequences:**

- **First sound moves from 95 s to 0.17 s (cached) or 12.6 s (cold)**, and the first note
  is already the generated signal. The product is a player from the first frame.
- **The toggle becomes position-aware.** It may only claim "generated" where generated
  audio exists. Seeking ahead of the frontier restarts the pipeline at that window and the
  control says so, which is honest and also the natural cache fill.
- **The producer needs a safe handoff.** The renderer writes while the audio callback
  reads, so the frontier is published as immutable chunks through an SPSC queue rather than
  a shared `Vec` — no unsafe, no lock in the callback.
- **ADR-001 is now actually implemented**, in its top-left cell: file source, producer
  unthrottled. The bounded-queue cell stays for live capture.
- **The alternative was rejected on measurement:** buffering one window and starting
  enhanced outright costs a full window of render (2.8 s) plus a prebuffer before any
  sound, and needs the queue before the first note. Starting on the original costs a decode
  and lets the frontier do the catching up.

---

## ADR-013 — The worker lives as long as the app, and each file owns its renderer

**Status:** accepted, v0.2.

**Context:** loading the weights costs 8 s on the M5 Max and 21.9 s on the 4060 Ti under
Windows. ADR-012 took the load out of the path to first sound by starting on the original,
but every play still paid it again — including a second file in the same window. The
obvious fix, a background daemon that keeps the model loaded, is wrong for a local player:
it holds roughly 3 GB and a GPU context for an app that may not be playing anything, and
nobody asked for a service.

**Decision:** the worker's lifetime is the process's, and nothing more.

- One `WorkerSession` per `flacify play`. The child starts lazily, on the first render that
  needs it. A cache hit or a full-band source never starts it (`crates/infer/src/session.rs`).
- Every render in that window borrows the same child (`ResidentModel` locks it per window),
  so a second file — dragged in, or opened after the first — skips the load.
- Closing the window drops the session, which drops the child (`Connection::drop` kills
  it). No daemon, no service, no idle model.
- A failed exchange drops the child and clears the session's slot, so the next render
  starts a fresh one. That is restart at the file boundary, not mid-render.
- Each file owns a cancellation token. Replacing the file sets it; the renderer returns at
  the next window boundary instead of racing the new file for the GPU, and a cancelled
  render is never cached (`crates/app/src/session.rs`, `render.rs`).

**Consequences:**

- The second uncached file in a run no longer pays the 8–22 s load; the first still does.
  That is the price of not keeping a service alive. **Not measured yet**: 12.6 s cold on
  the M5 Max includes the 8 s load, but the first window alone has not been timed, so the
  saving is an inference from the parts, not a number. It goes in `measurements.md` when a
  second file is played on the same machine.
- Drag-and-drop is now the feature that exercises the reuse: the window plays one file and
  takes another without restarting.
- Supervision is still partial (gap 10). A mid-render death fails that file and the next
  file retries with a new child; a model that wedges with no output and no error still
  blocks its caller.
- One worker means two renders never overlap. The cancellation token, not concurrency, is
  what makes a file switch quick.

---

## ADR-014 — One live pipeline for files, capture and the sink

**Status:** accepted, v1.0. Plan: [`v1.0-plan.md`](v1.0-plan.md), decisions D1–D4, D11–D16.

**Context:** the roadmap's v1.0 matrix has two cells — a bounded file path and a bounded
capture path — but they differ only in who produces the audio. The player already has
three file-shaped sources (`Whole`, `Progressive`, `Segmented`), each with its own
answers about starvation, position and the A/B ramp, and a fourth hand-written variant
would multiply that. At the same time the underrun policy has to change: a starved
segmented fill holds the playhead and writes silence (`player.rs:358-364`), which is
right for a missing cache segment and wrong for live audio, where silence is a gap.

**Decision:**

- `Source::Live` takes a `Feed`: the decoder for a file, the capture stream for the sink.
  The mixer, ramp, A/B, level match and starvation policy are the same code for both.
- Bounded wet and dry rings, with credit backpressure: the producer waits while the wet
  ring holds more than the buffer budget, so memory is `2 × budget × channels`, not the
  track length.
- Starvation plays the dry side from the delay ring, increments a dropout counter, and
  leaves A/B disabled with a stated reason until the buffer refills. Never a gap, never a
  silent stall.
- The live path is opt-in (`play --live`, `flacify sink`) in 1.0. The default first play
  keeps the progressive path; making the bounded path the default is 1.1's change, after
  the acceptance run has evidence.
- The sink routes between named devices and requires the user's loopback. No driver is
  bundled or linked; BlackHole is a documented prerequisite.
- Window length is a render parameter, so it joins the cache key and the source tier's
  identity. A preset that changes the frame grid must not error on an existing tier.

**Consequences:**

- One audio path to review instead of three-and-a-half; a change to the ramp or the
  starvation policy is made once.
- `Progressive` remains for the default path until 1.1, so the codebase is larger than the
  end state for one release. The plan says so rather than hiding it.
- A preset costs a fresh source tier and a fresh render, which is disk and time, and it is
  the honest cost of changing the model window.
- The macOS `.app` must carry `NSMicrophoneUsageDescription` or the sink dies at the TCC
  prompt; the release workflow owns that plist.
- No A/V sync claim: the sink is delayed by at least one window, always.

---

## ADR-015 — Playlists are a session queue, not a library

**Status:** accepted, 2026-11-27. Supersedes the "no playlist" scope note in the UI section
of [`architecture.md`](architecture.md) and the roadmap; it narrows that note rather than
reopening it.

**Context:** playing one file at a time makes the window a demo. Local `.m3u`/`.m3u8`/`.pls`
files and folders already name an order, and yt-dlp can list a YouTube playlist or the
`start_radio=1` mix behind one video. None of that needs a library, a database or a
persistent collection.

**Decision:**

- A queue is a list of entries and a cursor, built from one input: a folder, a playlist
  file, a URL, or a single file (a queue of one). It lives only as long as the window.
- Local entries expand at build time. A remote playlist is listed with
  `yt-dlp --flat-playlist` and each track is downloaded lazily, prefetching the next.
- `--radio` is explicit: a share link carrying `list=RD…&start_radio=1` still plays the one
  video it names. `--single` is the opposite opt-out for an explicit playlist URL.
- The window advances at track end and adds next/previous; the strip is a line, not a
  panel. `flacify` with no argument opens the window empty.
- No named playlists, no library scan, no persistence, no new crate.

**Consequences:**

- `playlist.rs` is small and testable with no device, network or model.
- A pause between remote tracks is a yt-dlp download unless the prefetch finished; the
  strip says "fetching" rather than pretending it is instant.
- The earlier "no playlist" line protected against becoming a mediocre music manager.
  Refusing the library keeps that guard while allowing the queue.

---

## ADR-016 — The app installs its own yt-dlp, and needs no ffmpeg for a URL

**Status:** accepted, 2026-11-28. Supersedes the `yt-dlp`/`ffmpeg` rows of
[`dependencies.md`](dependencies.md#external-programs), which said both were user-supplied
and that a missing ffmpeg was simply reported.

**Context:** a packaged app launches with no command line, so a user who installs it and
pastes a YouTube link hits whatever the machine already had. Measured on one Windows box
(2026-11-28): `yt-dlp` was present on `PATH` because some unrelated Python install put it
there, and `ffmpeg` was absent. The fetch asked yt-dlp for `-x --audio-format flac`, which
is what this build decodes, and yt-dlp downloaded the audio and then failed the
postprocessing step with `ffprobe and ffmpeg not found` — the bytes already spent. The
error named yt-dlp, not the missing tool, and the message suggested installing yt-dlp.

Two things were wrong with "user-supplied": the app can provision 6 GB of Python and
weights but asked a user to find a 24 MB binary themselves, and the FLAC request assumed a
toolchain the app never checked for.

**Decision:**

- **`yt-dlp` is installed by `flacify setup`**, as a standalone per-platform binary from
  its `latest` release into `<home>/runtime/bin`. Not a pip package: a URL then works on a
  machine that never installed the model, because it needs no Python or venv.
- **It is not a `required` step.** `is_ready` ignores it, so an install that plays local
  files is complete without it; `flacify setup` adds it, and a local-only user is never
  sent to a setup screen for a URL tool.
- **The app's copy is tried before `PATH`**, and `FLACIFY_YTDLP` overrides both. The
  binary's path is known, so nothing depends on the user `PATH` — which a GUI process
  cannot see change on Windows or macOS anyway.
- **ffmpeg is not installed.** Instead the fetch asks for a container YouTube already
  serves (`NATIVE_FORMAT`: AAC/MP4) when `ffmpeg` is not found, because yt-dlp only needs
  it to remux or transcode. With ffmpeg present it keeps asking for FLAC.
- **No `PATH` mutation and no elevation.** No winget/brew/apt/pacman, and no static ffmpeg
  binary. Dropping a binary in the app's own directory is the whole mechanism.

**Consequences:**

- A pasted URL works after `flacify setup` with no other tool installed. Measured on the
  same Windows box (2026-11-28): yt-dlp 2026.11.23 installed to `runtime/bin`, then a
  634.6 s video fetched and played with `ffmpeg` absent from `PATH`.
- **The no-ffmpeg path keeps the source's own AAC** rather than transcoding to FLAC. A
  lossy source is what a lossy-streaming service holds anyway, so nothing is lost that was
  not already lost; the cost is that a FLAC-only square-off is not available without
  ffmpeg. The format string falls back in order and every pick is a container
  `DECODABLE` lists, so a download cannot land in a container this build cannot read.
- **A static ffmpeg is not shipped**, deliberately: the only macOS build found
  (Evermeet, 9.1) is x86_64-only, so bundling it would break native Apple Silicon, and
  BtbN has no macOS build at all. Installing via a package manager would need elevation on
  Linux and a manager that may be absent — a worse failure than "keeps the AAC".
- `flacify diagnose` now prints where `ffmpeg` was found, next to `yt-dlp`, because it
  decides which format a fetch asks for.
- `is_ready` is about the model, so `plan()` steps carry `required`; a future step that
  only serves one feature follows the same rule instead of making the install look broken.

---

## ADR-017 — The A/B control is a switch, not a status line

**Status:** accepted, 2026-11-28. Narrows the UI note in [`architecture.md`](architecture.md)
that the switch "reports which side is live and whether generated audio exists"; the
position-aware enable rule of ADR-012 stands unchanged.

**Context:** reported after 1.1.5, whose fix was to wait out a model load: "the button is
stuck loading model for a long time even after the song started". Two faults combined.

`WorkerSession::is_loaded()` read the worker with `try_lock`. A forward pass holds that lock
for its whole duration, so a poll taken mid-window answered "not loaded" — the same shape of
bug `device()` was fixed for in 1.1.5, one level down. And `draw_toggle` tested that load
state *before* the side it plays, so the one control printed "Loading the model… 24 s" while
the model was loaded and the track was audible, and could not be clicked while it did.

**Decision:**

- **The button is a switch and nothing else.** `toggle_label(has_enhanced, live)` names which
  side is playing — "Hearing: original", "Hearing: generated top band", "Full-band source" —
  and has no path to a progress number. It stays enabled only where generated audio exists at
  the playhead, which is ADR-012's rule.
- **Readiness is its own panel.** `draw_render_status` draws a boxed group with
  `readiness_line`: "loading the model… 24 s", then "generating · 12 s of 210 s ready", then
  "generated to the playhead · 259 s of 268 s", and "generated audio ready · 268 s" only
  when the render finished. It disappears when there is no frontier to describe (a full-band
  file or a cache hit). The third reading is not a nicety: the first cut said "generated
  audio ready · 268 s" while the progress bar read 4%, which is a claim about three minutes
  of audio that did not exist yet. Seen on screen, fixed before it shipped.
- **Liveness is an atomic flag.** `is_loaded()` reads a `loaded: AtomicBool` set when the
  child starts and cleared when it is dropped or restarted, so a forward pass cannot make a
  running worker look unloaded. `model_is_loading` additionally treats a stopped render as
  not loading, so a failed load starts on the original rather than waiting forever.

**Consequences:**

- UI controls carry their own state; message text cannot disable or relabel one. This is the
  general rule the report asks for, not just this button.
- A load is described where descriptions live, and the switch never reads like a wedged
  renderer.
- The panel answers a question the button could not without lying: it says how far the
  generated side has got, which is what someone waiting actually wants to know.
- Verified on the reference Windows/CUDA box (2026-11-28): with the release binary on a track
  that has to render, the panel shows a load, the button shows a side, and the button is
  enabled as soon as the frontier reaches the playhead. The synthetic suite cannot see the
  timing; the run is recorded in [`measurements.md`](measurements.md).

---

## ADR-018 — A GUI-subsystem binary that takes its console back from a terminal

**Status:** accepted, 2026-11-29. Introduces `crates/app/src/platform.rs` and the
`windows_subsystem` attribute in `main.rs`.

**Context:** the Windows app opened a terminal behind its window. The exe was built as a
console-subsystem program, which a Start-menu or Explorer launch pairs with a console
window; and every child it started (`python.exe` for the worker, `uv`/`pip`/`curl`/`tar` and
`yt-dlp` through `process::run_streaming`, `taskkill` in the worker watchdog) either
inherited that console or allocated its own, so the terminal returned as a flash on each
render and each fetch. One binary serves both the player and the CLI, so the fix cannot be
"build a second, windowed exe for the player only".

**Decision:**

- **The single binary is windowed on Windows.** `#![cfg_attr(windows, windows_subsystem =
  "windows")]`, so no launch allocates a console.
- **The CLI borrows a console when one launched it.** `platform::attach_parent_console`
  runs first in `main`, calls `AttachConsole(ATTACH_PARENT_PROCESS)`, and reopens `CONOUT$`
  onto stdout and stderr, so `flacify probe song.mp3` from a terminal still prints. A
  double-click has no parent console; the attach fails and the player stays silent, which is
  what a window wants.
- **Children never get a console.** Every spawn is given `CREATE_NO_WINDOW` on Windows. This
  is unconditional because none of them is interactive: all are piped.
- **A windowed run logs to a file.** With no console, `tracing` writes to
  `<FLACIFY_HOME>/flacify.log` (truncated past 4 MB), and `flacify diagnose` names it, so a
  crash is not silent. `FLACIFY_LOG=stderr` forces stderr when that is wanted.

**Consequences:**

- The player opens with a window and nothing else, from Explorer, the Start menu, or a
  shortcut; a fetch or a model start no longer flashes a terminal.
- A GUI-subsystem exe does not block `cmd`, so `flacify --help` prints and the prompt
  returns immediately instead of waiting for the process. This is the accepted cost of one
  binary; the output is correct and complete.
- A crash during a windowed session leaves a log file where a console would have shown the
  panic.
- Verified 2026-11-29 on Windows 11: the release build launched without a parent console shows
  a window (`MainWindowTitle = flacify`) and no console; `flacify --version > out.txt` and
  `flacify diagnose` write their output; a console-less launch creates
  `<FLACIFY_HOME>/flacify.log`. A first cut that rebound `CONOUT$` over a redirected handle
  produced an empty file and was fixed before shipping (see [`measurements.md`](measurements.md)).
  Not re-run: a watched URL fetch for a `conhost.exe` child.

---

## ADR-019 — The window is a player shell, not a diagnostic panel

**Status:** accepted, 2026-11-29. Changes the UI layout from the single fixed column of
ADR-017's era to a Library / YouTube shell with a transport bar.

**Context:** the window was one 560×560 non-resizable column of stacked panels: a heading, the
A/B switch, a queue strip, a URL box, the spectrum, the waveform, the render status and the
metadata. It explained the product well and was not a player: no folder of files to choose
from, no art, no volume, no shuffle or repeat, and the diagnosis dominated every frame.

**Decision:**

- **Three regions.** A top bar (the name and the Library / YouTube switch), a content area
  (a grid of cards), and a bottom transport bar. The window is resizable, default 1180×780.
- **The bar is the player.** Prev / play / next, a draggable seek line with elapsed and total,
  volume with mute, shuffle and repeat, and the A/B switch. ADR-017 still holds: the switch is
  its own control and its caption names the side, never the renderer's progress.
- **The diagnosis moves to a drawer.** The spectrum, waveform, render status, metadata and
  warnings are unchanged in wording and live behind `Details`, drawn above the bar. Nothing is
  deleted; it stops dominating.
- **Library and YouTube are two views of the same queue.** The Library is the audio files in
  one folder, each with its own embedded cover; the YouTube view is the recently played
  downloads, each with the thumbnail yt-dlp wrote. A card in either plays the same way.
- **Two new data modules.** `scan.rs` reads a folder's tags, duration and cover with `lofty`;
  `store.rs` keeps the folder, recent plays and view settings in one small JSON file beside the
  cache. Neither is a database, and a corrupt store falls back to defaults rather than fail.

**Consequences:**

- The transport controls the product was missing (volume, shuffle, repeat, a folder view) are
  present, which is what makes it a player rather than a window on one file.
- The A/B switch is still reachable in every view, in its own accent.
- Volume is one gain over the mix, applied after the A/B, so the switch stays sample-locked at
  any level; it is verified by a test and a real listen.
- The old `draw_transport` and its section list survive for their ordering test; the live
  window draws the pieces it needs through `ui/details.rs`.

---

## ADR-020 — The library is a folder scan and a small store, not a database

**Status:** accepted, 2026-11-29. Introduces `scan.rs` and `store.rs`.

**Context:** a music player is expected to show the files it can play with their art. The repo
has no library, and the roadmap parked "library management" as "later, no trigger". Building a
scan-and-remember layer is the smallest thing that makes the player usable without committing
to a music database.

**Decision:**

- **The library is the audio files in one folder**, flat and sorted, the same set
  `batch::audio_files` walks, so a folder means the same to the view and to `flacify batch`.
- **Reading is per file with `lofty`**: title, artist, album, duration and the front-cover
  picture. A file that cannot be read is skipped with a note, never fatal.
- **The scan runs on a thread and fills the grid as rows arrive**, so a large folder shows its
  first cards immediately and never freezes the window.
- **The store is one JSON file** (`library.json`) with the folder, the recent plays (capped at
  50, de-duplicated by path or video id) and the view settings. A missing or corrupt file is
  defaults, not an error; the bad file is moved aside for a report, not deleted.

**Consequences:**

- The remembered folder opens on the next launch; the first run falls back to the platform
  music folder, and "Open folder…" is an in-window browser (no native dialog, which would cost
  a GTK/portal dependency on Linux).
- A replayed YouTube track is keyed by its URL and its video id, so a card's Radio button and
  its thumbnail work after the app restarts and across a store reload.
- Not a database: no watch-for-changes, no tags editing, no play counts. Those wait for a
  trigger, the same way the roadmap treats them.

---

## Open questions

1. **Runtime endgame.** Backlog E1-4 to E1-8: split the graph so the CoreML EP can take
   the convolutions, or move to libtorch/candle/MLX from Rust. ADR-010 buys the time. The
   Linux measurement (ORT CUDA EP at 0.545 vs torch's 0.453, and half the download) makes a
   split, platform-specific backend the likely end state: torch where Metal is the
   accelerator, ONNX Runtime where CUDA is.
2. **Where the toggle lives in the prototype.** With the sidecar at RTF 0.54 a 3-minute
   track renders in ~95 s, so the toggle can be file-based (render, then A/B between two
   decoded buffers) before the streaming queue exists (ADR-001's v0.4).
