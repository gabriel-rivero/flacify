<script lang="ts">
  import { onMount } from "svelte";
  import { invoke } from "@tauri-apps/api/core";
  import { listen } from "@tauri-apps/api/event";
  import { open as pickFolder } from "@tauri-apps/plugin-dialog";
  import type { ConfigView, PlayerState, Remote, Scan, Track } from "./types";
  import { clock } from "./types";
  import Sidebar from "./Sidebar.svelte";
  import LocalView from "./LocalView.svelte";
  import BrowseView from "./BrowseView.svelte";
  import Transport from "./Transport.svelte";
  import InstallModal from "./InstallModal.svelte";

  type View = "local" | "youtube" | "now";

  let view: View = $state("local");
  let folder: string | null = $state(null);
  let tracks: Track[] = $state([]);
  let problems: string[] = $state([]);
  let remote: Remote[] = $state([]);
  let query: string = $state("");
  // The install prompt, when a click needed something that is not on disk yet.
  let install: "model" | "url" | null = $state(null);
  // What to run once the install finishes, so the click is not lost: the user asked to
  // play or browse, and finishing the download should do what they asked.
  let afterInstall: (() => void) | null = null;

  /// A failed call that needs the model opens the modal instead of just saying so.
  function wantsModel(message: string): boolean {
    return message.includes("model is not installed");
  }

  /// The same, for the one tool a URL needs.
  function wantsYtDlp(message: string): boolean {
    return message.includes("yt-dlp is not installed");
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
    try {
      await invoke("open_local", {
        paths: tracks.map((track) => track.path),
        index,
      });
      view = "now";
    } catch (error) {
      const message = String(error);
      if (wantsModel(message)) {
        afterInstall = () => void playTrack(index);
        install = "model";
        notice = null;
        return;
      }
      notice = message;
    }
  }

  async function playRemote(item: Remote) {
    busy = `fetching ${item.title}`;
    try {
      await invoke("open_url", { url: item.url });
      view = "now";
      notice = null;
    } catch (error) {
      const message = String(error);
      if (wantsYtDlp(message)) {
        afterInstall = () => void playRemote(item);
        install = "url";
        notice = null;
      } else if (wantsModel(message)) {
        afterInstall = () => void playRemote(item);
        install = "model";
        notice = null;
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
      const message = String(error);
      if (wantsYtDlp(message)) {
        afterInstall = () => void runSearch();
        install = "url";
        notice = null;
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
      const message = String(error);
      if (wantsYtDlp(message)) {
        afterInstall = () => void loadHome(label);
        install = "url";
        notice = null;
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

  async function seek(seconds: number) {
    try {
      await invoke("seek", { seconds });
    } catch (error) {
      notice = String(error);
    }
  }

  onMount(() => {
    void loadConfig();
    void loadSurfaces();
    // `FLACIFY_PROMPT` opens a prompt on start, so the modal can be checked on a machine
    // where a synthetic click never reaches the webview.
    void invoke<string | null>("startup_prompt")
      .then((asked) => {
        if (asked === "model" || asked === "url") install = asked;
      })
      .catch(() => {
        // A missing prompt is the normal case; nothing to report.
      });
    let stop: (() => void) | undefined;
    void listen<PlayerState>("state", (event) => {
      state = { ...empty(), ...event.payload };
    }).then((unlisten) => {
      stop = unlisten;
    });
    return () => stop?.();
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
      {#if busy}
        <span class="weak">{busy}</span>
      {/if}
    </header>

    {#if notice}
      <p class="notice">{notice}</p>
    {/if}

    {#if view === "local"}
      <LocalView {tracks} {problems} {folder} onPlay={playTrack} onChooseFolder={chooseFolder} />
    {:else if view === "youtube"}
      <BrowseView
        items={remote}
        surfaces={surfaces}
        onPlay={playRemote}
        onSurface={(label) => loadHome(label)}
      />
    {:else}
      <section class="now">
        <h1>{state.title ?? "Nothing playing"}</h1>
        <p class="weak">{state.artist ?? ""}</p>
        {#if state.blocked}
          <p class="weak">{state.blocked}</p>
        {/if}
      </section>
    {/if}
  </main>

  <Transport {state} onPlay={() => control("play")} onPause={() => control("pause")} onSeek={seek} onEnhanced={setEnhanced} />
</div>

{#if install}
  <InstallModal
    kind={install}
    onClose={() => (install = null)}
    onInstalled={installed}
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

  header input {
    flex: 1;
    max-width: 520px;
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

  .now h1 {
    font-size: 26px;
    margin: 0;
  }
</style>
