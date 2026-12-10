<!-- The replies behind the rates: each prompt with the model's reply as it is and with a ranking's first units
     pushed, side by side. -->
<script lang="ts">
  import { Segmented, Tabs } from "@stdlogits/ledger";
  import { count, spaced, split, type RepliesSection } from "../lib/data";

  let { section }: { section: RepliesSection } = $props();

  const PAGE = 24;
  const keys = $derived(Object.keys(section.pushed));
  const rankings = $derived([...new Set(keys.map((key) => split(key)[0]))]);
  let pickedTry = $state<string | null>(null);
  const tried = $derived(pickedTry ?? section.tries[0]?.key ?? "");
  let pickedRanking = $state<string | null>(null);
  const ranking = $derived(pickedRanking ?? rankings[0] ?? "");
  const sizes = $derived(keys.filter((key) => split(key)[0] === ranking).map((key) => split(key)[1]));
  let size = $state("");
  let shown = $state(PAGE);

  const current = $derived(section.tries.find((t) => t.key === tried) ?? section.tries[0]);
  const chosenSize = $derived(sizes.includes(size) ? size : sizes[0]);
  const pushed = $derived(section.pushed[`${ranking}.${chosenSize}`]?.[tried] ?? []);
  $effect(() => { void [tried, ranking, chosenSize]; shown = PAGE; });
</script>

<div class="replies">
  <Tabs label="What the push is tried on" value={tried} onchange={(key) => { pickedTry = key; }}
    options={section.tries.map((t) => ({ value: t.key, label: t.title }))} />
  <div class="bar">
    <Tabs label="Ranking" value={ranking} onchange={(r) => { pickedRanking = r; }} options={rankings.map((r) => ({ value: r, label: spaced(r) }))} />
    {#if sizes.length > 1}
      <Segmented label="Size" value={chosenSize} onchange={(s) => { size = s; }} options={sizes.map((s) => ({ value: s, label: `first ${count(Number(s))}` }))} />
    {/if}
  </div>
  {#if current}
    <ol>
      {#each current.prompts.slice(0, shown) as prompt, i (i)}
        <li>
          <p class="prompt">{prompt}</p>
          <div class="pair">
            <div><span class="head">As it is</span><p>{current.plain[i] || "(empty)"}</p></div>
            <div class="pushed"><span class="head">Pushed</span><p>{pushed[i] ?? "–"}</p></div>
          </div>
        </li>
      {/each}
    </ol>
    {#if current.prompts.length > shown}
      <button type="button" class="more" onclick={() => { shown += PAGE; }}>Show {Math.min(PAGE, current.prompts.length - shown)} more of {current.prompts.length}</button>
    {/if}
  {/if}
</div>

<style>
  .replies { display: grid; gap: var(--s4); min-width: 0; }
  .bar { display: flex; flex-wrap: wrap; align-items: center; gap: var(--s3) var(--s5); }
  ol { display: grid; gap: var(--s2); }
  li { display: grid; gap: var(--s2); padding: var(--s3) var(--s4); border-radius: var(--r-box); background: var(--wash); }
  .prompt { color: var(--ink3); font: var(--type-small); }
  .pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: var(--s3); }
  .pair div { display: grid; gap: 2px; align-content: start; }
  .pair p { font: var(--type-small); white-space: pre-wrap; overflow-wrap: anywhere; }
  .pushed p { color: var(--ink); }
  .pair div:first-child p { color: var(--ink2); }
  .more { justify-self: start; padding: var(--s2) var(--s4); border: 0; border-radius: var(--r-pill); background: var(--wash); font: var(--type-control); cursor: pointer; transition: background var(--fast) var(--ease), scale var(--fast) var(--ease); }
  .more:active { scale: 0.97; }
  @media (hover: hover) { .more:hover { background: var(--wash2); } }
</style>
