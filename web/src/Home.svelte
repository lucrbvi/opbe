<script lang="ts">
  import { loadIndex, type Entry, type Section } from "./lib/data";
  import { href } from "./lib/route.svelte";

  let entries = $state<Entry[] | null>(null);
  $effect(() => { loadIndex().then((found) => { entries = found; }, () => { entries = []; }); });

  const KINDS: Record<Section["kind"], string> = {
    control: "control", rankings: "units", table: "numbers", replies: "replies", graph: "graph", samples: "prompts", circuit: "circuit",
  };
</script>

<section class="home">
  <h1>Experiments</h1>
  {#if entries === null}
    <p class="meta">Loading</p>
  {:else if entries.length === 0}
    <p class="empty">No experiment yet. Run one from experiments/, then scripts/views.py writes what this page shows.</p>
  {:else}
    <ul>
      {#each entries as entry, i (entry.name)}
        <li class="rise" style:--i={i}>
          <a href={href({ name: entry.name, k: null, layer: null })}>
            <span class="title">{entry.title}</span>
            <span class="meta">
              {entry.name}{#if entry.model}{" · "}{entry.model}{/if}{#if entry.run}{" · "}{entry.run.date} · {entry.run.gpu}, ${entry.run.estimated_usd.toFixed(2)}{/if}
            </span>
            <span class="kinds">
              {#each [...new Set(entry.kinds)] as kind (kind)}<span class="pill">{KINDS[kind]}</span>{/each}
            </span>
          </a>
        </li>
      {/each}
    </ul>
  {/if}
</section>

<style>
  .home { display: grid; gap: var(--s6); }
  h1 { font: var(--type-title); letter-spacing: -0.04em; }
  ul { display: grid; gap: var(--s2); }
  a { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: var(--s1) var(--s5); align-items: baseline; padding: var(--s4) var(--s5); border-radius: var(--r-row); background: var(--wash); transition: background var(--fast) var(--ease), scale var(--fast) var(--ease); }
  a:active { scale: 0.99; }
  @media (hover: hover) { a:hover { background: var(--wash2); } }
  .title { font: var(--type-label); }
  .meta { grid-column: 1; }
  .kinds { grid-column: 2; grid-row: 1 / span 2; align-self: center; display: flex; flex-wrap: wrap; justify-content: flex-end; gap: var(--s1); }
  .pill { padding: 2px var(--s2); border-radius: var(--r-pill); background: var(--wash2); color: var(--ink2); font: var(--type-meta); }
  .empty { color: var(--ink2); }
  @media (max-width: 640px) { a { grid-template-columns: minmax(0, 1fr); } .kinds { grid-column: 1; grid-row: auto; justify-content: flex-start; } }
</style>
