<!-- The experiments, the newest first: each one's question and the first thing its run found. -->
<script lang="ts">
  import { loadIndex, type Entry } from "./lib/data";
  import { href } from "./lib/route.svelte";

  let entries = $state<Entry[] | null>(null);
  $effect(() => { loadIndex().then((found) => { entries = found; }, () => { entries = []; }); });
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
            <span class="title">{entry.question}</span>
            <span class="found">{entry.findings[0]}</span>
            <span class="meta">
              {entry.date} · {entry.name}{#if entry.run}{" · "}{entry.run.gpu}, ${entry.run.estimated_usd.toFixed(2)}{/if}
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
  a { display: grid; gap: var(--s1); padding: var(--s4) var(--s5); border-radius: var(--r-row); background: var(--wash); transition: background var(--fast) var(--ease), scale var(--fast) var(--ease); }
  a:active { scale: 0.99; }
  @media (hover: hover) { a:hover { background: var(--wash2); } }
  .title { font: var(--type-label); }
  .found { max-width: 60em; color: var(--ink2); font: var(--type-small); }
  .empty { color: var(--ink2); }
</style>
