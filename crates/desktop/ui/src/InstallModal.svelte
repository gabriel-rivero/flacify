<script lang="ts">
  import { invoke } from "@tauri-apps/api/core";
  import { listen } from "@tauri-apps/api/event";

  export type InstallKind = "model" | "url";

  let {
    kind,
    onClose,
    onInstalled,
  }: {
    kind: InstallKind;
    onClose: () => void;
    onInstalled: () => void;
  } = $props();

  type Plan = {
    request: string;
    steps: { label: string; bytes: number; done: boolean }[];
    bytes: number;
    needed: boolean;
  };

  type InstallEvent = {
    kind: "planned" | "step" | "done";
    id: string | null;
    label: string | null;
    fraction: number | null;
    error: string | null;
  };

  let plan: Plan | null = $state(null);
  let running: boolean = $state(false);
  let step: string | null = $state(null);
  let fraction: number = $state(0);
  let error: string | null = $state(null);
  let stop: (() => void) | undefined;

  const what = $derived(
    kind === "model"
      ? "the model that reconstructs the high band"
      : "yt-dlp, which fetches audio from a URL",
  );

  function size(bytes: number): string {
    if (bytes <= 0) return "no download";
    const mb = bytes / 1_000_000;
    return mb >= 1000 ? `${(mb / 1000).toFixed(1)} GB` : `${Math.round(mb)} MB`;
  }

  $effect(() => {
    void invoke<Plan>("install_plan", { kind })
      .then((value) => {
        plan = value;
      })
      .catch((failure) => {
        error = String(failure);
      });
    void listen<InstallEvent>("install", (event) => {
      const payload = event.payload;
      if (payload.kind === "step") {
        step = payload.label ?? null;
        fraction = payload.fraction ?? 0;
      } else if (payload.kind === "done") {
        running = false;
        if (payload.error) {
          error = payload.error;
        } else {
          step = null;
          onInstalled();
          onClose();
        }
      }
    }).then((unlisten) => {
      stop = unlisten;
    });
    return () => stop?.();
  });

  async function start() {
    error = null;
    running = true;
    try {
      await invoke("install_start", { kind });
    } catch (failure) {
      running = false;
      error = String(failure);
    }
  }

  async function cancel() {
    try {
      await invoke("install_cancel");
    } catch (failure) {
      error = String(failure);
    }
    running = false;
  }
</script>

<div class="backdrop" role="presentation">
  <div class="modal" role="dialog" aria-modal="true" aria-labelledby="install-title">
    <h2 id="install-title">
      {kind === "model" ? "Install the model" : "Install yt-dlp"}
    </h2>
    <p class="weak">
      {#if kind === "model"}
        Playing a lossy file needs {what}. flacify downloads it once into its own folder and owns it.
      {:else}
        Playing from YouTube needs {what}. It is small, and flacify keeps its own copy so it never
        depends on what the machine already has.
      {/if}
    </p>

    {#if plan && plan.steps.length > 0}
      <ul class="steps">
        {#each plan.steps as entry (entry.label)}
          <li class:done={entry.done}>
            <span>{entry.label}</span>
            <span class="weak">{entry.done ? "done" : size(entry.bytes)}</span>
          </li>
        {/each}
      </ul>
      <p class="weak total">
        {plan.bytes > 0 ? `${size(plan.bytes)} to download` : "Nothing left to download"}
      </p>
    {/if}

    {#if running}
      <div class="progress">
        <p>{step ?? "starting"}</p>
        <progress max="1" value={fraction}></progress>
      </div>
    {/if}

    {#if error}
      <p class="failure">{error}</p>
    {/if}

    <div class="actions">
      {#if running}
        <button onclick={cancel}>Cancel</button>
      {:else}
        <button onclick={onClose}>Not now</button>
        <button class="primary" onclick={start} disabled={!plan}>
          {plan && plan.bytes > 0 ? `Download ${size(plan.bytes)}` : "Install"}
        </button>
      {/if}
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
    width: min(460px, 90vw);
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

  .steps {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 13px;
  }

  .steps li {
    display: flex;
    justify-content: space-between;
    gap: 12px;
  }

  .steps li.done span:first-child {
    color: var(--weak);
    text-decoration: line-through;
  }

  .total {
    border-top: 1px solid var(--line);
    padding-top: 8px;
  }

  .progress p {
    margin-bottom: 6px;
  }

  progress {
    width: 100%;
    height: 6px;
    accent-color: var(--accent);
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
