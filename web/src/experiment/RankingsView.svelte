<!-- Where a ranking's first units sit in the model, and who they are. A ranking is a circuit (the contrast and the
     place it was measured at) and a score; the field lights its first k units, the list shows its first ones with
     Neuron Lens's labels, and the bars how many of its first units each other ranking shares. -->
<script lang="ts">
  import { Meter, Segmented, Tabs } from "@stdlogits/ledger";
  import Field from "../circuit/Field.svelte";
  import { count, fixed, percent, pole, spaced, split, type RankingsSection } from "../lib/data";
  import UnitLine from "./UnitLine.svelte";

  let { section, slug }: { section: RankingsSection; slug: string } = $props();

  const circuits = $derived([...new Set(section.rankings.map((r) => split(r.name)[0]))]);
  let pickedCircuit = $state<string | null>(null);
  const circuit = $derived(pickedCircuit ?? split(section.rankings[0].name)[0]);
  const scores = $derived(section.rankings.filter((r) => split(r.name)[0] === circuit).map((r) => split(r.name)[1]));
  let pickedScore = $state<string | null>(null);
  const score = $derived(pickedScore ?? split(section.rankings[0].name)[1]);
  const ranking = $derived(section.rankings.find((r) => r.name === `${circuit}.${score}`)
    ?? section.rankings.find((r) => split(r.name)[0] === circuit)!);

  const SIZES = [10, 100, 1000, 10000];
  const sizes = $derived(SIZES.filter((size) => size <= section.k));
  let k = $state(100);
  let layer = $state<number | null>(null);

  const total = $derived(section.sites.reduce((sum, site) => sum + site.width, 0));
  /** The rank of each unit among the first section.k, the rest past every size. */
  const ranks = $derived.by(() => {
    const out = new Int32Array(total).fill(2 ** 31 - 1);
    ranking.top.forEach((u, i) => { out[u] = i + 1; });
    return out;
  });
  const listed = $derived(ranking.units.filter((u) => layer === null || u.layer === layer));
  const others = $derived(section.rankings.filter((r) => r.name !== ranking.name)
    .map((r) => ({ name: r.name, share: section.overlap[ranking.name]?.[r.name] ?? 0 })));
</script>

<div class="rankings">
  <div class="bar">
    {#if circuits.length > 1}
      <Tabs label="Circuit" value={circuit} onchange={(c) => { pickedCircuit = c; }}
        options={circuits.map((c) => ({ value: c, label: spaced(c) }))} />
    {/if}
    {#if scores.length > 1}
      <Segmented label="Score" value={split(ranking.name)[1]} onchange={(s) => { pickedScore = s; }}
        options={scores.map((s) => ({ value: s, label: s }))} />
    {/if}
    <Segmented label="Size" value={String(k)} onchange={(size) => { k = Number(size); }}
      options={sizes.map((size) => ({ value: String(size), label: `first ${count(size)}` }))} />
  </div>

  <Field sites={section.sites} layers={section.layers} {ranks} {k} {layer} onlayer={(chosen) => { layer = chosen; }} />

  <div class="panes">
    <div class="list">
      <p class="head">The first {ranking.units.length}{layer === null ? "" : `, in L${layer}`}</p>
      <ol>
        {#each listed as unit (unit.unit)}
          {@const side = pole(unit).side}
          <li>
            <span class="rank meta num">{ranking.top.indexOf(unit.unit) + 1}</span>
            <UnitLine {unit} layers={section.layers} {slug} {side}
              value="{fixed(unit.off)} → {fixed(unit.on)}" hint="Mean activation: baseline, then with the behaviour" />
          </li>
        {:else}
          <li class="meta">None of the first {ranking.units.length} is in L{layer}.</li>
        {/each}
      </ol>
    </div>
    {#if others.length}
      <div class="overlap">
        <p class="head">Shares of its first {count(section.k)}</p>
        <ul>
          {#each others as other (other.name)}
            <li><span>{spaced(other.name)}</span><Meter value={other.share} label="{percent(other.share)} shared" width={48} /><span class="num meta">{percent(other.share)}</span></li>
          {/each}
        </ul>
      </div>
    {/if}
  </div>
</div>

<style>
  .rankings { display: grid; gap: var(--s4); min-width: 0; }
  .bar { display: flex; flex-wrap: wrap; align-items: center; gap: var(--s3) var(--s5); }
  .panes { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--s5); }
  @media (min-width: 960px) { .panes { grid-template-columns: minmax(0, 1fr) 280px; } }
  .list, .overlap { display: grid; gap: var(--s2); align-content: start; min-width: 0; }
  ol { display: grid; gap: var(--s1); }
  li { display: grid; grid-template-columns: 32px minmax(0, 1fr); align-items: baseline; gap: var(--s2); padding: var(--s2) var(--s3); border-radius: var(--r-box); background: var(--wash); }
  .rank { text-align: right; }
  .overlap li { grid-template-columns: minmax(0, 1fr) auto 36px; align-items: center; font: var(--type-small); background: none; padding: var(--s1) 0; }
  .overlap .num { text-align: right; }
</style>
