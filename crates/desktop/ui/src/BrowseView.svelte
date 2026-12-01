<script lang="ts">
  import type { Remote } from "./types";
  import { clock } from "./types";

  let {
    items,
    onPlay,
    onHome,
  }: {
    items: Remote[];
    onPlay: (item: Remote) => void;
    onHome: () => void;
  } = $props();
</script>

<section>
  {#if items.length === 0}
    <div class="empty">
      <h2>Search YouTube, or load what is trending</h2>
      <p class="weak">Audio is fetched with yt-dlp when you play a track. Nothing is downloaded until then.</p>
      <button onclick={onHome}>Load trending</button>
    </div>
  {:else}
    <div class="grid scroll">
      {#each items as item (item.video_id)}
        <button class="tile" onclick={() => onPlay(item)}>
          <span class="thumb">
            {#if item.thumbnail}
              <img src={item.thumbnail} alt="" loading="lazy" />
            {/if}
            <span class="time">{clock(item.duration_secs)}</span>
          </span>
          <span class="title">{item.title}</span>
          <span class="weak artist">{item.artist ?? ""}</span>
        </button>
      {/each}
    </div>
  {/if}
</section>

<style>
  section {
    display: flex;
    flex-direction: column;
    min-height: 0;
    flex: 1;
  }

  .empty {
    margin: auto;
    text-align: center;
    display: flex;
    flex-direction: column;
    gap: 10px;
    align-items: center;
    max-width: 420px;
  }

  h2 {
    font-size: 18px;
    margin: 0;
  }

  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
    gap: 16px;
    padding-bottom: 16px;
    min-height: 0;
  }

  .tile {
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 0;
    background: transparent;
    border: none;
    text-align: left;
  }

  .thumb {
    position: relative;
    aspect-ratio: 16 / 9;
    border-radius: 8px;
    overflow: hidden;
    background: var(--raised);
    display: block;
  }

  .thumb img {
    width: 100%;
    height: 100%;
    object-fit: cover;
  }

  .time {
    position: absolute;
    right: 6px;
    bottom: 6px;
    background: rgb(0 0 0 / 0.75);
    border-radius: 4px;
    padding: 1px 5px;
    font-size: 11px;
    font-variant-numeric: tabular-nums;
  }

  .title {
    font-size: 13px;
    overflow: hidden;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
  }

  .artist {
    font-size: 12px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
</style>
