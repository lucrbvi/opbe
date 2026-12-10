<script lang="ts">
  import { count, loadIndex, percent, type Entry } from "./lib/data";
  import { href } from "./lib/route.svelte";

  let entries = $state<Entry[] | null>(null);
  $effect(() => { loadIndex().then((found) => { entries = found; }, () => { entries = []; }); });
</script>

<section class="home">
  <h1>Circuits</h1>
  {#if entries === null}
    <p class="meta">Loading</p>
  {:else if entries.length === 0}
    <p class="empty">No circuit yet. An experiment in experiments/ writes one to data/circuits.</p>
  {:else}
    <ul>
      {#each entries as entry, i (entry.name)}
        <li class="rise" style:--i={i}>
          <a href={href({ name: entry.name, k: null, layer: null })}>
            <span class="title">{entry.behavior.title}</span>
            <span class="meta">{entry.model} · first {count(entry.k)} of {count(entry.units)} units</span>
            {#if entry.at_k}
              <span class="facts num">
                <span data-tip="Replies showing the behaviour under the baseline prompt, with the circuit pushed on">on {percent(entry.at_k.on)}</span>
                <span data-tip="Replies still showing the behaviour under the eliciting prompt, with the circuit pushed off">off {percent(entry.at_k.off)}</span>
              </span>
            {/if}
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
  .title { font: var(--type-lead); }
  .meta { grid-column: 1; }
  .facts { grid-column: 2; grid-row: 1 / span 2; align-self: center; display: flex; gap: var(--s4); color: var(--ink2); font: var(--type-control); }
  .empty { color: var(--ink2); }
</style>
