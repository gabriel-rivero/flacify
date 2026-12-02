<script lang="ts">
  import { invoke } from "@tauri-apps/api/core";
  import type { Track } from "./types";
  import { clock } from "./types";

  let {
    tracks,
    problems,
    folder,
    opening,
    onPlay,
    onChooseFolder,
  }: {
    tracks: Track[];
    problems: string[];
    folder: string | null;
    /// The row being opened, so a click answers immediately instead of looking ignored.
    opening: number | null;
    onPlay: (index: number) => void;
    onChooseFolder: () => void;
  } = $props();

  // Artwork arrives as a data URL from one command per track, keyed by file name so two
  // tracks on one album share one fetch.
  let art = $state<Record<string, string>>({});

  $effect(() => {
    for (const track of tracks) {
      const name = track.art;
      if (!name || art[name]) continue;
      void invoke<string>("artwork", { name })
        .then((url) => {
          art[name] = url;
        })
        .catch(() => {
          // A missing picture keeps the row's placeholder; nothing else is worth saying.
        });
    }
  });
</script>

<section>
  {#if !folder}
    <div class="empty">
      <h2>Choose the folder your music lives in</h2>
      <p class="weak">flacify lists what it finds there and reads the tags. Nothing is moved or copied.</p>
      <button onclick={onChooseFolder}>Choose folder</button>
    </div>
  {:else if tracks.length === 0}
    <div class="empty">
      <h2>No audio in this folder</h2>
      <p class="weak">{folder}</p>
    </div>
  {:else}
    <p class="weak path">{folder}</p>
    {#if problems.length > 0}
      <ul class="problems">
        {#each problems as problem (problem)}
          <li class="weak">{problem}</li>
        {/each}
      </ul>
    {/if}

    <div class="list scroll">
      {#each tracks as track, index (track.path)}
        <button
          class="row"
          class:pending={opening === index}
          disabled={opening === index}
          onclick={() => onPlay(index)}
        >
          <span class="art">
            {#if track.art && art[track.art]}
              <img src={art[track.art]} alt="" />
            {/if}
          </span>
          <span class="title">{track.title}</span>
          <span class="weak artist">{track.artist ?? ""}</span>
          <span class="weak time">
            {opening === index ? "opening…" : clock(track.duration_secs)}
          </span>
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
    gap: 8px;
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

  .path {
    margin: 0;
    font-size: 12px;
  }

  .problems {
    margin: 0;
    padding-left: 18px;
    font-size: 12px;
  }

  .list {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-height: 0;
  }

  .row {
    display: grid;
    grid-template-columns: 40px 1fr 220px 60px;
    align-items: center;
    gap: 12px;
    text-align: left;
    background: transparent;
    border: 1px solid transparent;
    padding: 6px 8px;
  }

  .row:hover {
    background: var(--raised);
  }

  .row.pending {
    background: var(--raised);
    color: var(--accent);
  }

  .art {
    width: 40px;
    height: 40px;
    border-radius: 6px;
    background: var(--raised);
    overflow: hidden;
  }

  .art img {
    width: 100%;
    height: 100%;
    object-fit: cover;
  }

  .title {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .artist {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-size: 13px;
  }

  .time {
    text-align: right;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
  }
</style>
