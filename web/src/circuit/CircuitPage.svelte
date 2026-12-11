<!-- The whole circuit page of an experiment made by run.py, under its experiment's question and findings: where the
     first units sit, what pushing them does, what their level reads, the prompts token by token, and the units. -->
<script lang="ts">
  import { Segmented } from "@stdlogits/ledger";
  import { count, depthColor, loadCircuit, type Loaded } from "../lib/data";
  import { replace, router } from "../lib/route.svelte";
  import Control from "./Control.svelte";
  import Field from "./Field.svelte";
  import MonitorView from "./MonitorView.svelte";
  import Prompts from "./Prompts.svelte";
  import Units from "./Units.svelte";

  let { name }: { name: string } = $props();

  let loaded = $state<Loaded | null>(null);
  let failed = $state(false);
  $effect(() => { loadCircuit(name).then((data) => { loaded = data; }, () => { failed = true; }); });

  const total = $derived(loaded?.ranks.length ?? 0);
  const k = $derived(Math.min(router.route.k ?? loaded?.circuit.k ?? 0, total));
  const layer = $derived(router.route.layer);
  const tested = $derived(loaded?.circuit.experiment.ks ?? []);
  // The slider runs over sizes on a log scale, from one unit to every unit.
  const STEPS = 1000;
  const toSize = (step: number) => Math.round(Math.exp((step / STEPS) * Math.log(Math.max(total, 2))));
  const toStep = (size: number) => Math.round((Math.log(Math.max(size, 1)) / Math.log(Math.max(total, 2))) * STEPS);
</script>

{#if failed}
  <p class="lost">There is no circuit named {name} in data/circuits. <a class="prose-link" href="#/">See the circuits</a>.</p>
{:else if loaded}
  {@const { circuit, evaluation, traces, ranks } = loaded}
  <article class="page" style:--tint={layer === null ? undefined : depthColor(layer, circuit.layers)}>
    <header class="intro">
      <p class="meta">
        {circuit.model} · {count(total)} units · found on {circuit.pairs} prompts, tested on {circuit.experiment.held} others
        · {circuit.created.slice(0, 10)}{#if circuit.commit} · {circuit.commit.slice(0, 7)}{/if}
      </p>
      <dl class="prompts">
        <div><dt class="head">With the behaviour</dt><dd>{circuit.behavior.on ?? "No system prompt"}</dd></div>
        <div><dt class="head">Baseline</dt><dd>{circuit.behavior.off ?? "No system prompt"}</dd></div>
      </dl>
    </header>

    <section>
      <div class="bar">
        <h2>The first <span class="num">{count(k)}</span> units</h2>
        {#if tested.length}
          <Segmented label="Circuit size" value={String(k)} options={tested.map((size) => ({ value: String(size), label: count(size) }))}
            onchange={(size) => replace({ k: Number(size) })} />
        {/if}
        <input class="size" type="range" min="0" max={STEPS} value={toStep(k)} aria-label="Circuit size, on a log scale"
          oninput={(event) => replace({ k: toSize(Number(event.currentTarget.value)) })} />
      </div>
      <Field sites={circuit.sites} layers={circuit.layers} {ranks} {k} {layer} onlayer={(chosen) => replace({ layer: chosen })} />
    </section>

    <section>
      <h2>Control</h2>
      <Control curve={evaluation.curve} {k} />
    </section>

    <section>
      <h2>Monitor</h2>
      <MonitorView monitor={evaluation.monitor} />
    </section>

    <section>
      <h2>Prompts</h2>
      <Prompts {traces} {circuit} />
    </section>

    <section>
      <h2>Units</h2>
      <Units {circuit} {k} {layer} />
    </section>
  </article>
{:else}
  <p class="meta">Loading</p>
{/if}

<style>
  .page { display: grid; gap: var(--s8); transition: --tint var(--glide) var(--ease); }
  .intro { display: grid; gap: var(--s4); }
  h2 { font: var(--type-label); }
  section { display: grid; gap: var(--s5); min-width: 0; }
  .prompts { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: var(--s2); }
  .prompts div { display: grid; gap: var(--s1); padding: var(--s3) var(--s4); border-radius: var(--r-box); background: var(--wash); }
  .prompts dd { font: var(--type-small); }
  .bar { display: flex; flex-wrap: wrap; align-items: center; gap: var(--s4) var(--s5); }
  .bar h2 { margin-right: auto; }
  .size { flex: 1 1 200px; max-width: 320px; accent-color: var(--ink); }
  .lost { color: var(--ink2); }
</style>
