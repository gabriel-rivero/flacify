<script lang="ts">
  import type { PlayerState } from "./types";
  import { clock } from "./types";

  let {
    state,
    onPlay,
    onPause,
    onSeek,
    onEnhanced,
  }: {
    state: PlayerState;
    onPlay: () => void;
    onPause: () => void;
    onSeek: (seconds: number) => void;
    onEnhanced: (enabled: boolean) => void;
  } = $props();

  // The switch only exists where generated audio does, which is the engine's question,
  // not a guess from a duration.
  let canToggle = $derived(state.has_enhanced);
  let progress = $derived(
    state.duration_secs > 0 ? state.position_secs / state.duration_secs : 0,
  );
</script>

<footer>
  <div class="buttons">
    <button
      onclick={() => (state.playing ? onPause() : onPlay())}
      disabled={!state.title}
      title={state.playing ? "Pause" : "Play"}
    >
      {state.playing ? "Pause" : "Play"}
    </button>
  </div>

  <div class="track">
    <span class="title">{state.title ?? "Nothing playing"}</span>
    <span class="weak artist">{state.artist ?? ""}</span>
  </div>

  <div class="seek">
    <span class="weak">{clock(state.position_secs)}</span>
    <input
      type="range"
      min="0"
      max="1"
      step="0.001"
      value={progress}
      disabled={!state.title || state.duration_secs <= 0}
      oninput={(event) => {
        const fraction = Number((event.currentTarget as HTMLInputElement).value);
        onSeek(fraction * state.duration_secs);
      }}
    />
    <span class="weak">{clock(state.duration_secs)}</span>
  </div>

  <button
    class="switch"
    class:on={state.enhanced}
    disabled={!canToggle}
    title={state.blocked ?? "Switch between the original and the generated top band"}
    aria-pressed={state.enhanced}
    onclick={() => onEnhanced(!state.enhanced)}
  >
    <span class="label">{state.enhanced ? "Generated top band" : "Original"}</span>
    <span class="hint">{canToggle ? "A/B" : "unavailable"}</span>
  </button>
</footer>

<style>
  footer {
    grid-area: transport;
    display: grid;
    grid-template-columns: auto 1fr minmax(240px, 380px) auto;
    align-items: center;
    gap: 16px;
    padding: 0 20px;
    background: var(--panel);
    border-top: 1px solid var(--line);
  }

  .track {
    display: flex;
    flex-direction: column;
    min-width: 0;
  }

  .title {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .artist {
    font-size: 12px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .seek {
    display: grid;
    grid-template-columns: 44px 1fr 44px;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
    text-align: center;
  }

  .seek input {
    padding: 0;
    background: transparent;
    border: none;
    accent-color: var(--accent);
  }

  .switch {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 2px;
    min-width: 190px;
    padding: 8px 14px;
  }

  .switch.on {
    border-color: var(--accent);
    color: var(--accent);
  }

  .switch .label {
    font-size: 14px;
  }

  .switch .hint {
    font-size: 11px;
    color: var(--weak);
  }
</style>
