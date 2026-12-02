<script lang="ts">
  type Spectrum = {
    bins: number[];
    enhanced_bins: number[];
    cutoff_hz: number;
    sample_rate: number;
    bin_hz: number;
  };

  let { spectrum }: { spectrum: Spectrum | null } = $props();
  let canvas: HTMLCanvasElement | undefined = $state();

  // The one picture that explains the product: below the cutoff the curves sit on top of
  // each other, above it they part company.
  $effect(() => {
    const element = canvas;
    if (!element) return;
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

    const data = spectrum;
    if (!data || data.bins.length === 0) return;

    const nyquist = data.sample_rate / 2;
    // Log frequency from 40 Hz, which is how the ear hears the top octave.
    const xOf = (hz: number) => {
      const low = 40;
      const fraction = Math.log(Math.max(hz, low) / low) / Math.log(nyquist / low);
      return Math.min(Math.max(fraction, 0), 1) * width;
    };
    // dB from -90 to 0, the same window the `egui` spectrum uses.
    const yOf = (db: number) => {
      const clamped = Math.min(Math.max(db, -90), 0);
      return ((0 - clamped) / 90) * height;
    };

    // The generated band, shaded: the region above the cutoff the model reconstructed.
    const cutoff = xOf(data.cutoff_hz);
    ctx.fillStyle = "rgb(64 200 180 / 0.08)";
    ctx.fillRect(cutoff, 0, width - cutoff, height);

    const plot = (bins: number[], colour: string) => {
      ctx.beginPath();
      ctx.strokeStyle = colour;
      ctx.lineWidth = 1.25;
      for (let index = 0; index < bins.length; index += 1) {
        const hz = index * data.bin_hz;
        const x = xOf(hz);
        const y = yOf(bins[index]);
        if (index === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };

    plot(data.bins, "rgb(230 232 236 / 0.75)");
    if (data.enhanced_bins.length > 0) plot(data.enhanced_bins, "#40c8b4");

    // The cutoff itself.
    ctx.beginPath();
    ctx.strokeStyle = "#c8a03c";
    ctx.setLineDash([3, 3]);
    ctx.moveTo(cutoff, 0);
    ctx.lineTo(cutoff, height);
    ctx.stroke();
    ctx.setLineDash([]);
  });
</script>

<canvas
  bind:this={canvas}
  class="spectrum"
  aria-label="Spectrum: original against generated"
></canvas>

<style>
  .spectrum {
    width: 100%;
    height: 108px;
    background: var(--raised);
    border-radius: 6px;
  }
</style>
