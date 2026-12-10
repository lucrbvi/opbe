<!-- The circuit's units in rank order, with Neuron Lens's label for the pole the behaviour acts on. Choosing a
     layer in the field narrows the list to it. Only the first units an experiment lists carry labels. -->
<script lang="ts">
  import { Segmented } from "@stdlogits/ledger";
  import { count, depthColor, pole, unitHref, unitId, type Circuit, type Kind } from "../lib/data";
  import UnitMark from "./UnitMark.svelte";

  let { circuit, k, layer }: { circuit: Circuit; k: number; layer: number | null } = $props();

  const PAGE = 100;
  let kind = $state<"all" | Kind>("all");
  let query = $state("");
  let shown = $state(PAGE);

  const words = $derived(query.trim().toLowerCase());
  const matching = $derived(circuit.units.filter((unit) => {
    if (unit.rank > k || (layer !== null && unit.layer !== layer) || (kind !== "all" && unit.kind !== kind)) return false;
    if (!words) return true;
    const labels = unit.labels ? [unit.labels.plus, unit.labels.minus].map((label) => `${label?.fires ?? ""} ${label?.writes ?? ""}`).join(" ") : "";
    return `${unitId(unit)} ${labels}`.toLowerCase().includes(words);
  }));
  const listed = $derived(Math.min(k, circuit.units.length));
  $effect(() => { void [k, layer, kind, words]; shown = PAGE; });
</script>

<div class="units">
  <div class="bar">
    <Segmented label="Kind of unit" value={kind} onchange={(value) => { kind = value; }}
      options={[{ value: "all", label: "All" }, { value: "mlp", label: "MLP neurons" }, { value: "attn", label: "Attention neurons" }]} />
    <input type="search" placeholder="Search the labels" aria-label="Search the labels" bind:value={query} />
    <span class="meta">
      {count(matching.length)} {layer === null ? "" : `in L${layer} `}of the first {count(listed)}{#if listed < k}, the ones listed with labels{/if}
    </span>
  </div>
  <ol>
    {#each matching.slice(0, shown) as unit (unit.rank)}
      {@const at = pole(unit)}
      {@const label = unit.labels?.[at.side]}
      <li>
        <span class="rank meta">{count(unit.rank)}</span>
        <a class="id" href={unitHref(circuit.slug, unit)} target="_blank" rel="noreferrer">
          <UnitMark kind={unit.kind} color={depthColor(unit.layer, circuit.layers)} />{unitId(unit)}
          <span class="side" data-tip={at.louder ? "The behaviour makes this side of the unit louder" : "The behaviour makes this side of the unit quieter"}>{at.side === "plus" ? "+" : "−"} {at.louder ? "louder" : "quieter"}</span>
        </a>
        <span class="means num meta" data-tip="Mean activation over the replies: baseline, then with the behaviour">{unit.off.toFixed(2)} → {unit.on.toFixed(2)}</span>
        <p class="fires">{#if label}<span class="head">Fires on</span> {label.fires}{:else}<span class="meta">No label</span>{/if}</p>
        <p class="writes">{#if label}<span class="head">Writes</span> {label.writes}{/if}</p>
      </li>
    {/each}
  </ol>
  {#if matching.length > shown}
    <button type="button" class="more" onclick={() => { shown += PAGE; }}>Show {Math.min(PAGE, matching.length - shown)} more</button>
  {/if}
</div>

<style>
  .units { display: grid; gap: var(--s4); min-width: 0; }
  .bar { display: flex; flex-wrap: wrap; align-items: center; gap: var(--s3) var(--s4); }
  input { flex: 1 1 200px; max-width: 320px; padding: var(--s2) var(--s4); border: 0; border-radius: var(--r-pill); background: var(--wash); font: var(--type-small); }
  ol { display: grid; gap: var(--s1); }
  li { display: grid; grid-template-columns: 48px 220px 120px minmax(0, 1fr) minmax(0, 1fr); align-items: baseline; gap: var(--s2) var(--s4); padding: var(--s3) var(--s4); border-radius: var(--r-box); background: var(--wash); font: var(--type-small); }
  .rank { text-align: right; }
  .id { display: flex; align-items: center; gap: var(--s2); font: 600 14px/20px var(--display); white-space: nowrap; }
  .side { color: var(--ink3); font: var(--type-meta); cursor: help; }
  .fires, .writes { color: var(--ink2); }
  .head { margin-right: var(--s1); }
  .more { justify-self: start; padding: var(--s2) var(--s4); border: 0; border-radius: var(--r-pill); background: var(--wash); font: var(--type-control); cursor: pointer; transition: background var(--fast) var(--ease), scale var(--fast) var(--ease); }
  .more:active { scale: 0.97; }
  @media (hover: hover) { .more:hover { background: var(--wash2); } }
  @media (max-width: 900px) {
    li { grid-template-columns: 48px minmax(0, 1fr) auto; }
    .fires, .writes { grid-column: 2 / -1; }
  }
</style>
