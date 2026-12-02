<script lang="ts">
  import { invoke } from "@tauri-apps/api/core";
  import SpectrumPlot from "./SpectrumPlot.svelte";

  type Waveform = {
    bars: number[];
    bar_secs: number;
    duration_secs: number;
    frontier_secs: number;
    has_enhanced: boolean;
  };

  type Spectrum = {
    bins: number[];
    enhanced_bins: number[];
    cutoff_hz: number;
    sample_rate: number;
    bin_hz: number;
    chunks: number;
  };

  let {
    position,
    playing,
    onSeek,
  }: {
    position: number;
    playing: boolean;
    onSeek: (seconds: number) => void;
  } = $props();

  let waveform: Waveform | null = $state(null);
  let spectrum: Spectrum | null = $state(null);
  let canvas: HTMLCanvasElement | undefined = $state();

  // The same two figures the `egui` window draws, from the same engine buffers. Polled
  // while playing and once when the track changes; the audio thread never notifies.
  $effect(() => {
    let live = true;
    const load = async () => {
      try {
        const [shape, bins] = await Promise.all([
          invoke<Waveform>("waveform"),
          invoke<Spectrum>("spectrum"),
        ]);
        if (!live) return;
        waveform = shape;
        spectrum = bins;
      } catch {
        // A track that cannot draw keeps the flat panel; nothing else to say here.
      }
    };
    void load();
    const timer = setInterval(() => {
      if (playing) void load();
    }, 200);
    return () => {
      live = false;
      clearInterval(timer);
    };
  });

  function draw() {
    const element = canvas;
    if (!element || !waveform) return;
    const ratio = window.devicePixelRatio || 1;
    const width = element.clientWidth;
    const height = element.clientHeight;
    if (width === 0 || height === 0) return;
    // Resizing the backing store clears it and resets the transform, so only assign it
    // when the size really changed; `setTransform` keeps the scale absolute thereafter.
    const pixelWidth = Math.round(width * ratio);
    const pixelHeight = Math.round(height * ratio);
    if (element.width !== pixelWidth || element.height !== pixelHeight) {
      element.width = pixelWidth;
      element.height = pixelHeight;
    }
    const ctx = element.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const bars = waveform.bars;
    if (bars.length === 0) return;
    const mid = height / 2;
    // The engine's grid gives at least one bar per second, so a short track really is a
    // few wide bars. Drawing them as they come is the honest picture.
    const barWidth = width / bars.length;
    for (let index = 0; index < bars.length; index += 1) {
      const seconds = index * waveform.bar_secs;
      // Rendered bars are the product; the rest is dimmed until the frontier arrives.
      const reached = !waveform.has_enhanced || seconds < waveform.frontier_secs;
      ctx.fillStyle = reached ? "#40c8b4" : "#40464e";
      const reach = Math.max(Math.sqrt(bars[index]) * (mid - 3), 1);
      ctx.fillRect(index * barWidth, mid - reach, Math.max(barWidth - 1, 1), reach * 2);
    }

    // The playhead.
    if (waveform.duration_secs > 0) {
      const x = (position / waveform.duration_secs) * width;
      ctx.fillStyle = "#e6e8ec";
      ctx.fillRect(x, 0, 1.5, height);
    }
  }

  // Reads both, so it runs once the element is bound and again when new bars arrive.
  $effect(() => {
    void waveform;
    void canvas;
    void position;
    draw();
  });

  function seek(event: MouseEvent) {
    const element = event.currentTarget as HTMLElement;
    if (!waveform || waveform.duration_secs <= 0) return;
    const rect = element.getBoundingClientRect();
    const fraction = Math.min(Math.max((event.clientX - rect.left) / rect.width, 0), 1);
    onSeek(fraction * waveform.duration_secs);
  }
</script>

<div class="graphs">
  <canvas
    bind:this={canvas}
    class="waveform"
    aria-label="Waveform, click to seek"
    onclick={seek}
  ></canvas>
  <SpectrumPlot spectrum={spectrum} />
</div>

<style>
  .graphs {
    display: flex;
    flex-direction: column;
    gap: 10px;
    width: min(680px, 90%);
  }

  .waveform {
    width: 100%;
    height: 72px;
    background: var(--raised);
    border-radius: 6px;
    cursor: pointer;
  }
</style>
