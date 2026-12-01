<script lang="ts">
  type View = "local" | "youtube" | "now";

  let {
    view,
    folder,
    trackCount,
    onNavigate,
    onChooseFolder,
  }: {
    view: View;
    folder: string | null;
    trackCount: number;
    onNavigate: (view: View) => void;
    onChooseFolder: () => void;
  } = $props();

  const items: { id: View; label: string }[] = [
    { id: "youtube", label: "YouTube" },
    { id: "local", label: "Local" },
    { id: "now", label: "Now playing" },
  ];
</script>

<nav>
  <h1>flacify</h1>

  {#each items as item (item.id)}
    <button
      class:active={view === item.id}
      onclick={() => onNavigate(item.id)}
    >
      {item.label}
    </button>
  {/each}

  <div class="folder">
    {#if folder}
      <p class="weak">{trackCount} tracks</p>
      <button onclick={onChooseFolder}>Change folder</button>
    {:else}
      <p class="weak">No folder set</p>
      <button onclick={onChooseFolder}>Choose folder</button>
    {/if}
  </div>
</nav>

<style>
  nav {
    grid-area: side;
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 16px 12px;
    background: var(--panel);
    border-right: 1px solid var(--line);
    min-height: 0;
  }

  h1 {
    font-size: 18px;
    margin: 0 0 12px 6px;
    letter-spacing: 0.02em;
  }

  button {
    text-align: left;
    background: transparent;
    border: 1px solid transparent;
  }

  button:hover {
    background: var(--raised);
  }

  button.active {
    background: var(--raised);
    border-color: var(--line);
    color: var(--accent);
  }

  .folder {
    margin-top: auto;
    padding: 8px 6px 0;
    border-top: 1px solid var(--line);
    font-size: 12px;
  }

  .folder button {
    width: 100%;
    text-align: center;
  }
</style>
