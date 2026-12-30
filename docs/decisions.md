# Decisions

Status: current, 2026-12-29. One page per decision: context, decision, consequences.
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

**Status:** superseded by ADR-018, 2026-12-01. Kept for the reasoning that chose it.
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

**Status:** superseded by ADR-019, 2026-12-01, for the library and persistence questions.
The queue itself stands. Supersedes the "no playlist" scope note in the UI section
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

## Open questions

1. **Runtime endgame.** Backlog E1-4 to E1-8: split the graph so the CoreML EP can take
   the convolutions, or move to libtorch/candle/MLX from Rust. ADR-010 buys the time. The
   Linux measurement (ORT CUDA EP at 0.545 vs torch's 0.453, and half the download) makes a
   split, platform-specific backend the likely end state: torch where Metal is the
   accelerator, ONNX Runtime where CUDA is.
2. **Where the toggle lives in the prototype.** With the sidecar at RTF 0.54 a 3-minute
   track renders in ~95 s, so the toggle can be file-based (render, then A/B between two
   decoded buffers) before the streaming queue exists (ADR-001's v0.4).

## ADR-018 — Tauri replaces egui for the app shell

**Status:** accepted, 2026-12-01. Supersedes ADR-005.

**Context:** ADR-005 chose `egui` for one window with a spectrum and a waveform. A
library-shaped player (sidebar, browsable Local and YouTube, a persistent transport, a
track list with artwork) is a different amount of chrome, and `egui` makes every row,
hover state and grid cell hand-painted code. The engine did not change: decode, the
mixer, the cache and the A/B switch are the same Rust either way.

**Decision:**
- The app is **Tauri 2** with a Svelte 5 front end. `crates/app` becomes a library the
  shell links, so there is one engine and two front ends (the `egui` CLI window and the
  app) rather than two audio implementations.
- The engine modules that know nothing about a window move into `lib.rs`. The `egui`
  window, the CLI and `first_run` stay in the binary.
- The webview is the platform's own: WKWebView on macOS, WebView2 on Windows,
  WebKitGTK on Linux. Nothing is bundled.

**Consequences:**
- Three real costs, accepted deliberately:
  - **Memory.** A webview costs roughly 90 MB over a native window (Tauri's own issue
    tracker measured this across platforms). "Cheap to start, cheap to leave" is weaker
    than it was.
  - **Linux.** `webkit2gtk-4.1` and `libgtk-3-0` become build and runtime dependencies,
    and the build must target an old enough glibc to run on the oldest supported distro.
  - **A JS toolchain.** `npm` and a lockfile now sit between a change and a running app.
- "The binary is the app" stops being true: the shell links the platform webview, so the
  shipped `.app`/`.exe`/`.deb` is no longer self-contained in the way it was.
- What is gained: the spectrum and waveform become canvas draws over numbers the engine
  already produces, and a track list is a `{#each}` instead of a painter.
- The version series of `tauri` and `@tauri-apps/api` must be aligned, or the bundler
  refuses to build. That is a new failure mode the `egui` build did not have.

## ADR-019 — A library is allowed, and the queue is still not a media manager

**Status:** accepted, 2026-12-01. Supersedes ADR-015.

**Context:** ADR-015 refused a library scan and any persistence, on the grounds that a
session queue was enough to listen through and that a library is how a good enhancer
becomes a mediocre music player. `docs/risks.md` R18 named "a library appears in the
design" as the tripwire for exactly that. The tripwire fired: the product now opens into
a browsable library, and a player that forgets its folder every launch is not one.

**Decision:**
- A **local index** is allowed: one configured folder, walked into tagged rows, cached
  at `library/index.json` and rescanned by mtime and size.
- **Settings persist** in `config.json`: the folder, the last track, the volume, the
  window size.
- Still refused, unchanged from ADR-015: named playlists, favourites, play history,
  accounts, sync, and any cloud catalogue.
- YouTube discovery is **yt-dlp against public pages**, not the Data API: no key, no
  OAuth, no account, and the same single-process-tree property the rest of the app has.

**Consequences:**
- The bound is now "one folder, no curation". If named playlists or favourites appear,
  that is a second tripwire and it should be argued as a new ADR, not slipped in.
- The index is a cache, never a source of truth: deleting it is always safe, and a
  version bump discards it rather than migrating.
- `lofty` now reads album, year, track number, duration and embedded art, because a list
  with only title and artist is not a library.

## ADR-020 — The generated band is the default, and the switch is the comparison

**Status:** accepted, 2026-12-01.

**Context:** ADR-012 starts playback on the original and promotes once the renderer is
ahead, and the mixer waited two seconds of margin before promoting. In practice the first
seconds of every track were the original for a reason no listener asked for, and on the
segmented path (`auto_promote: false`) promotion never happened at all, so a cached track
sat on the original until the switch was pressed.

**Decision:**
- A track that has a generated side plays it from the first frame the renderer has
  reached. No margin beyond the renderer being level with the playhead.
- The A/B switch is how a listener hears the original: pressing it is the comparison, and
  it is the only thing that turns the original back on (ADR-017's rule that a control
  carries only its own state, applied to the default).
- `hold_promotion` still exists and still wins: a blind A/B run must not promote on its
  own.

**Consequences:**
- The product is audible immediately rather than after a margin, which is the point of it.
- A listener who preferred the original by default can press the switch; the choice
  survives for the track because promotion happens once.
- A track whose render has not reached the playhead still starts on the original, because
  there is nothing else to play. That is ADR-012's rule, unchanged.

---

## ADR-021 — The now-playing picture is a still cover, not the video

**Status:** accepted, 2026-12-02. Video is explicitly out of scope for now.

**Context:** a YouTube track is fetched as audio only (ADR-016), and the now-playing view
had nothing to draw but a title and the two graphs. The question was whether to render the
video alongside the enhanced audio; the sync is the part that looks hard.

It is not the hard part. The engine already reads both sides of the switch at the same
absolute frame (`player.rs`, `live.rs`), and the segment path sets `D = 0`, so the playhead
is the source timeline: `video_frame = position_frames / 48_000`. The `total_latency_secs`
the panel prints is *read-ahead* within one source, not an offset between what is seen and
heard. What is actually missing is a video path: no decoder in the tree (`Cargo.lock` has
no `libvpx`, `dav1d` or `ffmpeg`; `symphonia` is audio only), and no media element in the
webview. Unresolved and unmeasured: whether decoding video on the same GPU pushes the model
past RTF 1.0 and forces passthrough — measured RTF is 0.75–0.84 on M1 (`measurements.md`),
with no headroom proven under a video load.

**Decision:**
- **Show a still cover now; skip video.** The picture is the file's embedded artwork when
  it has one, else the YouTube thumbnail addressed by the download's video id
  (`i.ytimg.com/vi/<id>/hqdefault.jpg`, served straight to the window; the CSP already
  allows that host, as the browse grid proves). The id needs no extra fetch: a download
  lives in `<downloads>/<video id>/`, so the directory name is the key.
- `library::cover_for` owns the choice: embedded art (stored once in the art cache by
  content hash) wins over the thumbnail. `youtube::thumbnail_of_download` answers only for
  a file under the downloads root with a real id, so a local file and a `url-` hash fall
  through. One `Cover` value rides in `PlayerState`, computed once at install.
- **If video comes back, this is the ground to start from:** the sync is `position / rate`
  driven at the UI's poll rate, not `currentTime` set blindly; the GPU budget is the thing
  to measure first, against the passthrough rule (ADR-012's spirit: never stutter); and a
  large share of YouTube music is a static image, so the payoff needs checking before a
  decoder is added.

**Consequences:**
- The now-playing view has a face with no new dependency, no decoder and no GPU cost.
- The cover is a still, so it cannot fall out of sync or fight the renderer for the GPU.
- A future video ADR starts from a stated baseline: sample-locked playhead available, no
  decode path, GPU headroom unmeasured.

---

## ADR-022 — The Windows app is a GUI program, and its children never open a console

**Status:** accepted, 2026-12-02. Introduces `crates/desktop/src/main.rs`'s
`windows_subsystem` attribute and `attach_parent_console`, and `CREATE_NO_WINDOW` in
`crates/app/src/process.rs` and `crates/infer/src/python.rs`.

**Context:** the built app opened a terminal behind its window on Windows. The desktop
crate had no `windows_subsystem` attribute, so it was a console-subsystem program and
Explorer or the Start menu paired every launch with a console. Even with that fixed, a GUI
process has no console, and every child it starts (`python.exe` for the worker, and
`uv`/`pip`/`curl`/`tar`/`yt-dlp`/`taskkill` through the engine) would allocate one of its
own, bringing the terminal back as a flash on every render and fetch. A release shipped
with the symptom, so this records the decision and the fix.

**Decision:**
- **The desktop binary is windowed on Windows.** `#![cfg_attr(all(windows,
  not(debug_assertions)), windows_subsystem = "windows")]`, so no launch allocates a
  console. Debug builds keep the console for `cargo run`.
- **The diagnostics borrow a console.** The `--plan-test`, `--play-test`, `--self-test`,
  `--wave-test` and `--browse-test` flags run against the packaged binary from a terminal,
  so `attach_parent_console` calls `AttachConsole(ATTACH_PARENT_PROCESS)` and reopens
  `CONOUT$` onto stdout and stderr. It is skipped when the process already has a std
  handle, so `> out.txt` keeps its redirect.
- **Every child is spawned headless.** `Command::creation_flags(CREATE_NO_WINDOW)` on
  Windows in the one process runner and the worker spawn/watchdog. All of them are piped
  and non-interactive, so nothing is lost.
- **The CLI stays a separate console binary.** Unlike the single-binary branch, the GUI and
  `flacify` are different executables here, so the CLI needs no console reattachment.

**Consequences:**
- The installed app opens a window and nothing else; a fetch or a model start no longer
  flashes a terminal.
- A child that fails still has its piped output read into the error, because
  `CREATE_NO_WINDOW` suppresses the window, not the pipes.
- The subsystem attribute is the code fact behind "no console"; the diagnostic attach is
  the one place the GUI still depends on the console API.

---

## ADR-023 — Cookies come from the browser by name, and transient failures back off

**Status:** accepted, 2026-12-03.

**Context:** yt-dlp sometimes answers "Sign in to confirm you're not a bot". The remedy is
the account's cookies. Three shapes were possible: store an exported cookie blob, embed a
browser, or let yt-dlp read the browser's live store by name. Separately, a direct InnerTube
`player` request was tried (2026-12-03) and returned `UNPLAYABLE` with no stream URLs, so
bypassing yt-dlp for media is not a shortcut — it needs the token and signature machinery
yt-dlp already owns.

**Decision:**
- **Pass the browser name, never a cookie.** Every yt-dlp call gets `--cookies-from-browser
  <name>`. The name lives in `config.json` (`FLACIFY_COOKIES_FROM_BROWSER` overrides it), so
  yt-dlp re-reads the live store each run and an expired sign-in is fixed by signing in
  again, not re-exporting.
- **Classify the failure.** `youtube::classify` maps yt-dlp's text to a typed `UrlProblem`
  (bot check, stale cookies, missing tool, network, other); the window branches on the value
  rather than matching stderr.
- **Back off only transient kinds.** Network and bot-check failures retry with bounded
  exponential backoff; a missing tool or stale cookie does not. Setup downloads are untouched.
- **Offer only installed browsers.** `browsers.rs` checks profile directories per platform;
  yt-dlp's nine names are the register, and an unknown name is rejected.

**Consequences:**
- An expired sign-in needs no cookie file: sign in to the browser again.
- Safari needs Full Disk Access and Chromium a Keychain unlock; the modal says so instead of
  echoing yt-dlp's error.
- Cookies apply to search and listing too, so recommendations personalize slightly.
- The bot-check wording is the documented form; a miss returns `Other` rather than a wrong
  action, so it is safe to extend when a real failure names a new phrase.

---

## ADR-024 — The macOS app is ad-hoc signed, because an unsealed bundle reads as damaged

**Status:** accepted, 2026-12-07. Supersedes the "signed by nobody" stance in the roadmap
for the ad-hoc case; a Developer ID + notarisation still waits on a certificate.

**Context:** The 1.5.0 `.dmg` shipped a `flacify.app` that Gatekeeper kills a few seconds
after a browser download opens it. `codesign --verify` and `spctl --assess` both failed with
"code has no resources but signature indicates they must be present": the bundler left the
inner binary with its linker signature (`flags=0x20002(adhoc,linker-signed)`,
`Sealed Resources=none`, no `CodeResources`) while the bundle has `icon.icns`, so the
signature no longer matched the bundle. With `com.apple.quarantine` set, `syspolicyd` scanned,
errored (`NSOSStatusErrorDomain -67056`), and reported `Terminating process due to Gatekeeper
rejection` — the "damaged and can't be opened" dialog. Right-click → Open does not clear a
*damaged* app; only `xattr -dr com.apple.quarantine` did. Tauri signs the finished bundle only
when an identity is given, and none was configured.

**Decision:** The release job passes `APPLE_SIGNING_IDENTITY: -` (ad-hoc, no certificate, no
cost) to `tauri build`, so the bundler seals the finished bundle and its resources. A
`vars.APPLE_SIGNING_IDENTITY` repository variable overrides the `-` once a real identity
exists, so the same job becomes the notarised one without a workflow change. The README leads
with `xattr -dr com.apple.quarantine` (which clears both this block and a damaged older copy) and
names System Settings → Privacy & Security → Open Anyway for a user without a terminal, since
recent macOS removed the right-click → Open bypass.

**Consequences:**
- The scan no longer errors: the damaged build's `syspolicyd` logged `Returning match error
  … NSOSStatusErrorDomain -67056` and killed the process with no prompt, whereas the ad-hoc build
  logs `evaluateScanResult: 0` and `Prompt shown … waiting for response` — the one-time
  "unidentified developer" prompt, which a user answers with Open. A headless `open` leaves that
  prompt unanswered and syspolicyd still terminates it, so "prompt appears" is what was verified,
  not "the prompt was accepted".
- `codesign --verify --deep --strict` passes on the bundle; `spctl --assess` still rejects it,
  because ad-hoc signing is not notarisation. That is the gate the certificate buys, not a bug.
- Ad-hoc signing does not improve the Windows or `.deb` artifacts, which have their own gates.
- A real Developer ID needs no code change: set the repo variable and add the notarisation
  secrets (`APPLE_ID`/`APPLE_PASSWORD`/`APPLE_TEAM_ID` or an App Store Connect key).

---

## ADR-025 — The front end types the framework stopped shipping itself

**Status:** accepted, 2026-12-29. Applies the 2026-12-29 dependency refresh: symphonia 0.6,
eframe 0.38, cpal 0.18, lofty 0.26, base64 0.23, tauri 2.13, svelte 5.63, vite 8,
typescript 6.

**Context:** The refresh is routine except for one question it opened. Svelte 5.60 stopped
declaring `*.svelte` as a global module, and TypeScript 6 (and 7, tsgo) checks side-effect
imports such as `./app.css` by default, so `npx tsc --noEmit` — which CI runs — failed on
`main.ts`'s two imports as soon as svelte moved off 5.59. `svelte-check` suggests
`@sveltejs/ts-content-mapper` to fix it: a 0.2.x dev dependency that maps Svelte files to
something the type checker understands. TypeScript 5.9 with svelte 5.59 still passed, so
the alternative was to hold the front end at the old tree.

**Decision:** `crates/desktop/ui/src/env.d.ts` carries the two declarations the toolchain no
longer provides: `/// <reference types="vite/client" />` for the CSS import, and
`declare module "*.svelte"` exporting a Svelte `Component<Record<string, unknown>>`. No
content-mapper dependency is added; the shim is seven lines of checked-in types and moves
with `typescript` when the next major changes the rules again.

The rest of the refresh has no decision of its own: it is `cargo update` plus the API
changes each new major documents — `symphonia` 0.6's `probe` returning the reader and
`AudioDecoder`/`GenericAudioBufferRef` (decoders still apply the packet trim themselves),
`eframe` 0.38's `App::ui(&mut Ui, …)` replacing `update(&Context, …)`, `cpal` 0.18's
`StreamConfig` arriving by value because it is `Copy`, `lofty` 0.26's `Accessor::date`
(`Timestamp`) replacing `Accessor::year`. `deny.toml`'s ignore list was rewritten to match
the advisories that actually fire now: `quick-xml` and `proc-macro-error` left the tree,
`paste` now arrives through `lofty`, and the advisory IDs for `ttf-parser` and the
`zvariant`/`zbus_names` pair had drifted from the database.

**Consequences:**
- The front end stays current without carrying a 0.2.x dependency for type declarations;
  the cost is that the `*.svelte` shim is untyped enough that a component's props are not
  checked through `tsc` alone (`svelte-check` covers that, and it already reported errors
  before this refresh, so it is not yet a CI gate).
- A future svelte or typescript major will break `tsc` again, and this ADR says to fix it
  in `env.d.ts` rather than by pinning the old tree.
- `deny.toml` now sets `unmaintained = "all"`, so an unmaintained crate in a dependency
  fails the check instead of a cargo-deny default deciding it; the five ignores are
  reassessed on the next egui, lofty or winit bump.

---

## ADR-026 — Generated by default, and playback waits for the prebuffer

**Status:** accepted, 2026-12-30. Supersedes the first bullet of ADR-020 ("no margin
beyond the renderer being level with the playhead") and the promotion it relied on.

**Context:** Two reports against 1.5.2. A fresh render showed the switch reading
"Original" and turning itself on a moment later, and the app started playing the instant
the stream was installed, before the renderer had produced a second of audio. Both come
from the same gap. `Mixer::progressive` started with `use_enhanced` off and relied on
`promote_if_ready` to flip it once the frontier passed the playhead, and only the `egui`
window ran the prebuffer rule (`should_start` in `ui.rs`): the app shell's `App::install`
called `set_playing(true)` as soon as a `Playback` existed.

**Decision:**
- The progressive mixer starts with the generated side selected. The promotion machinery
  (`auto_promote`, `promoted`, `promote_if_ready`) is gone; a toggle off stays off, and
  the one thing that turns the generated side off from code is `Controls::hold_original`
  (the blind A/B run, D8).
- One rule, `flacify::start::should_start`, and both front ends call it: the `egui`
  window in its frame loop, the app shell from `App::maybe_start` on the 100 ms state
  timer and on state polls. `App::install` no longer starts a streaming playback; it
  records when the track opened.
- The prebuffer is 2 s of generated audio ahead of the playhead (`start::prebuffer_frames`).
  A cold model load is waited out however long it takes; only a loaded renderer still
  behind gets the 30 s budget and then starts on the original.
- A listener pressing play ends the wait: their ask outranks the prebuffer.

**Consequences:**
- A track that has to render starts on the generated band, never on the original and then
  switching under the listener.
- `flacify play --smoke` no longer prints a promotion time; the switch line says which
  side is playing, which is the same fact.
- The slow CPU box still hears the original after the budget, unchanged from before.
- The two front ends can no longer disagree about when the first note plays: there is one
  function and two callers.
