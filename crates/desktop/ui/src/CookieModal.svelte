<script lang="ts">
  import { invoke } from "@tauri-apps/api/core";
  import type { BrowserView, UrlError } from "./types";

  let {
    reason,
    onClose,
    onReady,
  }: {
    reason: "bot_check" | "cookies_stale";
    onClose: () => void;
    onReady: () => void;
  } = $props();

  let browsers: BrowserView[] = $state([]);
  let selected: string | null = $state(null);
  let testing: boolean = $state(false);
  let saving: boolean = $state(false);
  let testOk: string | null = $state(null);
  let failure: UrlError | null = $state(null);

  const chromeFamily = ["brave", "chrome", "chromium", "edge", "vivaldi"];

  const guidance = $derived.by(() => {
    if (selected === "safari") {
      return "macOS may require Full Disk Access for Flacify (System Settings → Privacy & Security) so it can read Safari's cookies.";
    }
    if (selected && chromeFamily.includes(selected)) {
      return "macOS may ask for Keychain access to decrypt this browser's cookies. Click Allow when it does.";
    }
    return "";
  });

  $effect(() => {
    void invoke<BrowserView[]>("cookie_browsers")
      .then((list) => {
        browsers = list;
        const chosen = list.find((b) => b.configured) ?? list.find((b) => b.present) ?? list[0];
        selected = chosen?.name ?? null;
      })
      .catch((error) => {
        failure = asError(error);
      });
  });

  function asError(error: unknown): UrlError {
    if (error && typeof error === "object" && "kind" in error) {
      const value = error as { kind: string; message?: string };
      return { kind: value.kind, message: value.message ?? String(error) };
    }
    return { kind: "other", message: String(error) };
  }

  async function test() {
    if (!selected) return;
    testing = true;
    failure = null;
    testOk = null;
    try {
      testOk = await invoke<string>("probe_url", { browser: selected });
    } catch (error) {
      failure = asError(error);
    } finally {
      testing = false;
    }
  }

  async function use() {
    if (!selected) return;
    saving = true;
    failure = null;
    try {
      await invoke("set_cookies_from_browser", { browser: selected });
      onReady();
    } catch (error) {
      failure = asError(error);
    } finally {
      saving = false;
    }
  }
</script>

<div class="backdrop" role="presentation">
  <div class="modal" role="dialog" aria-modal="true" aria-labelledby="cookie-title">
    <h2 id="cookie-title">Import cookies from a browser</h2>
    <p class="weak">
      {#if reason === "cookies_stale"}
        Your browser's YouTube sign-in looks stale. Sign in again in the browser, then pick it
        here — or pick another browser you're signed into YouTube with.
      {:else}
        YouTube wants a signed-in session for this request. Pick the browser you're signed into
        YouTube with. flacify asks yt-dlp to read its cookies live; it never stores them.
      {/if}
    </p>

    <label class="field">
      <span>Browser</span>
      <select bind:value={selected}>
        {#each browsers as browser (browser.name)}
          <option value={browser.name} disabled={!browser.present}>
            {browser.label}{browser.present ? "" : " (not found)"}
          </option>
        {/each}
      </select>
    </label>

    {#if guidance}
      <p class="weak">{guidance}</p>
    {/if}

    {#if testOk}
      <p class="ok">Cookies work: {testOk}</p>
    {/if}
    {#if failure}
      <p class="failure">{failure.message}</p>
    {/if}

    <p class="weak">
      Importing cookies lets flacify reach the same content as that signed-in account. They are
      read locally and never uploaded. On a shared machine, sign out of the browser afterwards.
    </p>

    <div class="actions">
      <button onclick={onClose} disabled={saving}>Not now</button>
      <button onclick={test} disabled={!selected || testing || saving}>
        {testing ? "Testing…" : "Test"}
      </button>
      <button class="primary" onclick={use} disabled={!selected || saving}>
        Use this browser
      </button>
    </div>
  </div>
</div>

<style>
  .backdrop {
    position: fixed;
    inset: 0;
    background: rgb(0 0 0 / 0.55);
    display: grid;
    place-items: center;
    z-index: 10;
  }

  .modal {
    width: min(480px, 90vw);
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 20px 22px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    box-shadow: 0 12px 40px rgb(0 0 0 / 0.5);
  }

  h2 {
    margin: 0;
    font-size: 17px;
  }

  p {
    margin: 0;
    font-size: 13px;
    line-height: 1.5;
  }

  .field {
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 13px;
  }

  select {
    padding: 6px 8px;
    border-radius: 8px;
    border: 1px solid var(--line);
    background: var(--bg);
    color: inherit;
  }

  .ok {
    color: var(--accent);
  }

  .failure {
    color: var(--error);
  }

  .actions {
    display: flex;
    justify-content: flex-end;
    gap: 8px;
    margin-top: 4px;
  }

  .primary {
    border-color: var(--accent);
    color: var(--accent);
  }
</style>
