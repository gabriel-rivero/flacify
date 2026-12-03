<script lang="ts">
  import { onMount } from "svelte";
  import { invoke } from "@tauri-apps/api/core";
  import { listen } from "@tauri-apps/api/event";
  import { open as pickFolder } from "@tauri-apps/plugin-dialog";
  import type { ConfigView, PlayerState, Remote, Scan, Track, UrlError } from "./types";
  import { clock } from "./types";
  import Sidebar from "./Sidebar.svelte";
  import LocalView from "./LocalView.svelte";
  import BrowseView from "./BrowseView.svelte";
  import Transport from "./Transport.svelte";
  import InstallModal from "./InstallModal.svelte";
  import CookieModal from "./CookieModal.svelte";
  import Graphs from "./Graphs.svelte";

  type View = "local" | "youtube" | "now";

  let view: View = $state("local");
  let folder: string | null = $state(null);
  let tracks: Track[] = $state([]);
  let problems: string[] = $state([]);
  let remote: Remote[] = $state([]);
  let query: string = $state("");
  // Whether a clicked YouTube result seeds its radio mix instead of the single video.
  let radio: boolean = $state(false);
  // The install prompt, when a click needed something that is not on disk yet.
  let install: "model" | "url" | null = $state(null);
  /// The library row being opened, so a click has an immediate answer.
  let opening: number | null = $state(null);
  // What to run once the install finishes, so the click is not lost: the user asked to
  // play or browse, and finishing the download should do what they asked.
  let afterInstall: (() => void) | null = null;

  /// Open a prompt, but only if there is something to install.
  ///
  /// The engine answers "the model is not installed" from state it may have read before an
  /// install finished, so the prompt asks the plan rather than trusting the error: an empty
  /// prompt with nothing to install is the worst of both.
  ///
  /// `needed` is the whole test, not the download size. The sidecar sources are embedded, so
  /// a step that has to run after an app update costs 0 bytes: gating the modal on `bytes > 0`
  /// hid it and left the click with only an error and no way to repair the install.
  async function prompt(kind: "model" | "url", after: () => void) {
    let needed = true;
    try {
      const plan = await invoke<{ needed: boolean }>("install_plan", { kind });
      needed = plan.needed;
    } catch (failure) {
      notice = String(failure);
      return;
    }
    if (!needed) {
      // Nothing left to install, so the failure is real. Say so instead of re-running the
      // click: click, reject, "nothing to install", click again was a silent loop.
      notice = "that failed, and there is nothing left to install — see the message below";
      return;
    }
    afterInstall = after;
    install = kind;
    notice = null;
  }
  /// The cookie prompt, when a click failed because YouTube wanted a signed-in session.
  let cookieProblem: "bot_check" | "cookies_stale" | null = $state(null);
  let afterCookies: (() => void) | null = null;

  /// Read the stable `kind` off a rejected command, whether it is a UrlError or a string.
  function classify(error: unknown): UrlError {
    if (error && typeof error === "object" && "kind" in error) {
      const failure = error as { kind: string; message?: string };
      return { kind: failure.kind, message: failure.message ?? String(error) };
    }
    return { kind: "other", message: String(error) };
  }

  async function promptCookies(kind: "bot_check" | "cookies_stale", after: () => void) {
    // Already asking: do not stack a second modal on the same failure.
    if (cookieProblem) return;
    afterCookies = after;
    cookieProblem = kind;
    notice = null;
  }

  let busy: string | null = $state(null);
  let notice: string | null = $state(null);
  let state: PlayerState = $state({
    title: null,
    artist: null,
    position_secs: 0,
    duration_secs: 0,
    playing: false,
    enhanced: false,
    has_enhanced: false,
    blocked: null,
    error: null,
    loading: null,
    cover: null,
  });

  const empty = (): PlayerState => ({
    title: null,
    artist: null,
    position_secs: 0,
    duration_secs: 0,
    playing: false,
    enhanced: false,
    has_enhanced: false,
    blocked: null,
    error: null,
    loading: null,
    cover: null,
  });

  async function loadConfig() {
    try {
      const config = await invoke<ConfigView>("get_config");
      folder = config.music_folder;
      if (folder) await rescan();
    } catch (error) {
      notice = `settings: ${String(error)}`;
    }
  }

  async function rescan() {
    try {
      const scan = await invoke<Scan>("scan_library");
      apply(scan);
    } catch (error) {
      notice = String(error);
    }
  }

  function apply(scan: Scan) {
    tracks = scan.tracks;
    problems = scan.problems;
    folder = scan.root;
  }

  async function chooseFolder() {
    // The picker call itself can fail: a denied plugin permission rejects here rather
    // than returning null. Outside a try that was an unhandled rejection, and the click
    // looked like it did nothing at all.
    try {
      const picked = await pickFolder({ directory: true, multiple: false });
      if (typeof picked !== "string") return;
      busy = "scanning";
      const scan = await invoke<Scan>("set_music_folder", { folder: picked });
      apply(scan);
      view = "local";
      notice = null;
    } catch (error) {
      notice = `folder: ${String(error)}`;
    } finally {
      busy = null;
    }
  }

  let surfaces: { label: string }[] = $state([]);

  async function loadSurfaces() {
    try {
      surfaces = await invoke<{ label: string }[]>("youtube_surfaces");
    } catch (error) {
      notice = `browse: ${String(error)}`;
    }
  }

  async function playTrack(index: number) {
    // The row that was clicked gets a spinner while the engine opens the file. The backend
    // also announces "opening <name>", which reaches the transport through `state.loading`;
    // this one is what the list can show without waiting for a state tick.
    opening = index;
    view = "now";
    try {
      await invoke("open_local", {
        paths: tracks.map((track) => track.path),
        index,
      });
    } catch (error) {
      const message = String(error);
      if (message.includes("model is not installed")) {
        void prompt("model", () => void playTrack(index));
        return;
      }
      notice = message;
    } finally {
      opening = null;
    }
  }

  async function playRemote(item: Remote, seed: boolean = radio) {
    busy = `fetching ${item.title}`;
    try {
      await invoke("open_url", { url: item.url, radio: seed });
      view = "now";
      notice = null;
    } catch (error) {
      const { kind, message } = classify(error);
      if (kind === "missing_tool") {
        void prompt("url", () => void playRemote(item, seed));
      } else if (kind === "model") {
        void prompt("model", () => void playRemote(item, seed));
      } else if (kind === "bot_check" || kind === "cookies_stale") {
        void promptCookies(kind, () => void playRemote(item, seed));
      } else {
        notice = message;
      }
    } finally {
      busy = null;
    }
  }

  async function runSearch() {
    const text = query.trim();
    if (!text) return;
    busy = "searching";
    try {
      remote = await invoke<Remote[]>("search", { query: text });
      view = "youtube";
      notice = null;
    } catch (error) {
      const { kind, message } = classify(error);
      if (kind === "missing_tool") {
        void prompt("url", () => void runSearch());
      } else if (kind === "bot_check" || kind === "cookies_stale") {
        void promptCookies(kind, () => void runSearch());
      } else {
        notice = message;
      }
    } finally {
      busy = null;
    }
  }

  async function loadHome(label?: string) {
    busy = label ? `loading ${label}` : "loading";
    try {
      remote = await invoke<Remote[]>("youtube_home", { label: label ?? null });
      notice = null;
    } catch (error) {
      const { kind, message } = classify(error);
      if (kind === "missing_tool") {
        void prompt("url", () => void loadHome(label));
      } else if (kind === "bot_check" || kind === "cookies_stale") {
        void promptCookies(kind, () => void loadHome(label));
      } else {
        notice = message;
      }
    } finally {
      busy = null;
    }
  }

  /// Run whatever the blocked click was, now that the install finished.
  function installed() {
    const next = afterInstall;
    afterInstall = null;
    install = null;
    next?.();
  }

  async function control(command: "play" | "pause") {
    try {
      await invoke(command);
    } catch (error) {
      notice = String(error);
    }
  }

  async function setEnhanced(value: boolean) {
    try {
      await invoke("toggle", { enabled: value });
    } catch (error) {
      notice = String(error);
    }
  }

  async function step(direction: "next" | "prev") {
    busy = direction === "next" ? "next" : "previous";
    try {
      await invoke("step", { direction });
    } catch (error) {
      // Advancing into an uncached track can need the model or yt-dlp just as a click
      // does, so it opens the same prompt instead of showing a CLI instruction.
      const message = String(error);
      if (message.includes("model is not installed")) {
        void prompt("model", () => void step(direction));
      } else if (message.includes("yt-dlp is not installed")) {
        void prompt("url", () => void step(direction));
      } else {
        notice = message;
      }
    } finally {
      busy = null;
    }
  }

  async function setVolume(level: number) {
    // Applied locally first so the slider does not stutter on the round trip.
    state = { ...state, volume: level };
    try {
      await invoke("volume", { level });
    } catch (error) {
      notice = String(error);
    }
  }

  async function seek(seconds: number) {
    try {
      await invoke("seek", { seconds });
    } catch (error) {
      notice = String(error);
    }
  }

  // The now-playing cover as something an <img> can load. A thumbnail address is used
  // directly; embedded art is fetched once by its cache name through the `artwork`
  // command, and an `artUrl` cache keeps a re-render from re-fetching the same picture.
  let coverUrl: string | null = $state(null);
  let artUrl: Record<string, string> = $state({});
  let cover = $derived(state.cover);
  $effect(() => {
    const current = cover;
    if (!current) {
      coverUrl = null;
      return;
    }
    if (current.kind === "remote") {
      coverUrl = current.url;
      return;
    }
    const cached = artUrl[current.name];
    if (cached) {
      coverUrl = cached;
      return;
    }
    void invoke<string>("artwork", { name: current.name })
      .then((url) => {
        artUrl[current.name] = url;
        coverUrl = url;
      })
      .catch(() => {
        // A missing picture leaves the placeholder; nothing else is worth saying.
        coverUrl = null;
      });
  });

  onMount(() => {
    // The same keys the `egui` window uses, and the same guard: typing in search must not
    // fire them.
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) return;
      if (event.key === " ") {
        event.preventDefault();
        void control(state.playing ? "pause" : "play");
      } else if (event.key === "n") {
        void step("next");
      } else if (event.key === "p") {
        void step("prev");
      }
    };
    window.addEventListener("keydown", onKey);
    void loadConfig();
    void loadSurfaces();
    // `FLACIFY_PROMPT` opens a prompt on start, so the modal can be checked on a machine
    // where a synthetic click never reaches the webview.
    void invoke<string | null>("autoplay")
      .then((path) => {
        if (path) view = "now";
      })
      .catch(() => {
        // No autoplay track is the normal case.
      });
    void invoke<string | null>("startup_prompt")
      .then((asked) => {
        if (asked === "model" || asked === "url") install = asked;
      })
      .catch(() => {
        // A missing prompt is the normal case; nothing to report.
      });
    let stop: (() => void) | undefined;
    let autoclearing = false;
    void listen<PlayerState>("state", (event) => {
      state = { ...empty(), ...event.payload };
      // A track that ended moves the queue forward by itself, because the app has no frame
      // loop to notice. The command answers once per track, so this cannot cascade.
      if (!autoclearing) {
        autoclearing = true;
        void invoke<boolean>("take_auto_advance")
          .then((ended) => {
            if (ended) void step("next");
          })
          .catch(() => {
            // Nowhere to advance is not an error worth interrupting playback for.
          })
          .finally(() => {
            autoclearing = false;
          });
      }
    }).then((unlisten) => {
      stop = unlisten;
    });
    return () => {
      stop?.();
      window.removeEventListener("keydown", onKey);
    };
  });
</script>

<div class="shell">
  <Sidebar
    {view}
    {folder}
    trackCount={tracks.length}
    onNavigate={(next) => (view = next)}
    onChooseFolder={chooseFolder}
  />

  <main>
    <header>
      <input
        type="search"
        placeholder="Search your library and YouTube"
        bind:value={query}
        onkeydown={(event) => {
          if (event.key === "Enter") void runSearch();
        }}
      />
      {#if view === "youtube"}
        <label
          class="radio-toggle"
          title="Play the clicked video's radio mix instead of the single video"
        >
          <input type="checkbox" bind:checked={radio} />
          radio
        </label>
      {/if}
      {#if busy}
        <span class="weak">{busy}</span>
      {/if}
    </header>

    {#if notice}
      <p class="notice">{notice}</p>
    {/if}

    {#if view === "local"}
      <LocalView
        {tracks}
        {problems}
        {folder}
        {opening}
        onPlay={playTrack}
        onChooseFolder={chooseFolder}
      />
    {:else if view === "youtube"}
      <BrowseView
        items={remote}
        surfaces={surfaces}
        onPlay={playRemote}
        onSurface={(label) => loadHome(label)}
      />
    {:else}
      <section class="now">
        <span class="cover" class:empty={!coverUrl}>
          {#if coverUrl}
            <img src={coverUrl} alt="" />
          {/if}
        </span>
        <h1>{state.title ?? "Nothing playing"}</h1>
        <p class="weak">{state.artist ?? ""}</p>
        {#if state.title}
          <Graphs position={state.position_secs} playing={state.playing} onSeek={seek} />
        {/if}
        {#if state.blocked}
          <p class="weak">{state.blocked}</p>
        {/if}
      </section>
    {/if}
  </main>

  <Transport
    {state}
    onPlay={() => control("play")}
    onPause={() => control("pause")}
    onSeek={seek}
    onEnhanced={setEnhanced}
    onStep={step}
    onVolume={setVolume}
  />
</div>

{#if install}
  <InstallModal
    kind={install}
    onClose={() => (install = null)}
    onInstalled={installed}
  />
{/if}

{#if cookieProblem}
  <CookieModal
    reason={cookieProblem}
    onClose={() => {
      cookieProblem = null;
      afterCookies = null;
    }}
    onReady={() => {
      const next = afterCookies;
      cookieProblem = null;
      afterCookies = null;
      next?.();
    }}
  />
{/if}

<style>
  .shell {
    display: grid;
    grid-template-columns: 220px 1fr;
    grid-template-rows: 1fr 84px;
    grid-template-areas:
      "side main"
      "transport transport";
    height: 100%;
  }

  main {
    grid-area: main;
    display: flex;
    flex-direction: column;
    min-height: 0;
    padding: 16px 20px;
    gap: 12px;
    overflow: hidden;
  }

  header {
    display: flex;
    align-items: center;
    gap: 12px;
  }

  header input[type="search"] {
    flex: 1;
    max-width: 520px;
  }

  .radio-toggle {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
    white-space: nowrap;
    cursor: pointer;
    user-select: none;
  }

  .notice {
    margin: 0;
    color: var(--amber);
    font-size: 13px;
  }

  .now {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    flex: 1;
    gap: 4px;
  }

  .cover {
    width: 148px;
    height: 148px;
    border-radius: 8px;
    overflow: hidden;
    background: var(--raised);
    flex: 0 0 auto;
  }

  .cover.empty {
    display: none;
  }

  .cover img {
    width: 100%;
    height: 100%;
    object-fit: cover;
  }

  .now h1 {
    font-size: 26px;
    margin: 0;
  }
</style>
