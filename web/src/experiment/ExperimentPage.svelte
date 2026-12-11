<!-- One experiment, the same way every time: the question it answers, what its run found, how it was run (folded),
     then its sections. Each section is its title, the one sentence of what to see in it, its figure drawn by the
     component of its kind, and beneath it how to read the figure. -->
<script lang="ts">
  import { Expander } from "@stdlogits/ledger";
  import CircuitPage from "../circuit/CircuitPage.svelte";
  import { loadView, type Section, type View } from "../lib/data";
  import BarsView from "./BarsView.svelte";
  import ControlView from "./ControlView.svelte";
  import GraphView from "./GraphView.svelte";
  import RankingsView from "./RankingsView.svelte";
  import RepliesView from "./RepliesView.svelte";
  import RolloutsView from "./RolloutsView.svelte";
  import SamplesView from "./SamplesView.svelte";
  import TableView from "./TableView.svelte";

  let { name }: { name: string } = $props();

  let view = $state<View | null>(null);
  let failed = $state(false);
  $effect(() => { loadView(name).then((found) => { view = found; }, () => { failed = true; }); });

  /** How to read the kinds that read the same way in every experiment; a table or bars say it themselves. */
  const READ: Partial<Record<Section["kind"], string>> = {
    control: "A row per ranking; each column pairs a size with what is pushed: the ranking's first units (tinted) or a control. A cell is the share of replies that show the behaviour, and beneath it their fluency (mean log-probability per token, nearer 0 is more fluent).",
    rankings: "The field is the model, a column per layer from left to right: the lit cells are the ranking's first units. The list names its first units with Neuron Lens's labels; the bars are how many of its first units each other ranking shares.",
    graph: "A column per layer that holds a unit, from left to right. Dot: MLP neuron; tile: attention neuron; size: how many units it feeds; filled: in the circuit. An edge is as wide as it moves its target; dashed, it lowers it.",
    replies: "Each prompt, with the model's reply as it is and with the chosen ranking's first units pushed.",
    samples: "Each prompt with the share of its replies the judges labelled as showing the behaviour, and its replies folded beneath it.",
  };
  const minutes = (seconds: number) => (seconds < 90 ? `${Math.round(seconds)} s` : `${Math.round(seconds / 60)} min`);
</script>

{#if failed}
  <p class="lost">There is no experiment named {name} in data/circuits. <a class="prose-link" href="#/">See the experiments</a>.</p>
{:else if view}
  <article class="page">
    <header class="intro">
      <h1>{view.question}</h1>
      <p class="meta">
        {view.date} · {view.name}{#if view.model}{" · "}{view.model}{/if}
        {#if view.run}{" · "}{view.run.commit.slice(0, 7)} · {view.run.gpu}, {minutes(view.run.container_seconds)},
          ${view.run.estimated_usd.toFixed(2)}{/if}
      </p>
      <div class="findings">
        <p class="head">What the run found</p>
        <ol>{#each view.findings as finding, i (i)}<li>{finding}</li>{/each}</ol>
      </div>
      {#if view.method.length}
        <Expander label="How it was run" openLabel="Fold">
          <div class="method">{#each view.method as paragraph, i (i)}<p>{paragraph}</p>{/each}</div>
        </Expander>
      {/if}
    </header>

    {#each view.sections as section, i (i)}
      <section>
        <div class="said">
          <h2>{section.title}</h2>
          <p class="takeaway">{section.takeaway}</p>
        </div>
        {#if section.kind === "circuit"}
          <CircuitPage {name} />
        {:else if section.kind === "control"}
          <ControlView {section} />
        {:else if section.kind === "rankings"}
          <RankingsView {section} slug={view.slug ?? ""} />
        {:else if section.kind === "table"}
          <TableView {section} />
        {:else if section.kind === "bars"}
          <BarsView {section} />
        {:else if section.kind === "replies"}
          <RepliesView {section} />
        {:else if section.kind === "samples"}
          <SamplesView {section} />
        {:else if section.kind === "rollouts"}
          <RolloutsView {section} {name} slug={view.slug ?? ""} />
        {:else if section.kind === "graph"}
          <GraphView {section} slug={view.slug ?? ""} />
        {/if}
        {#if section.read ?? READ[section.kind]}<p class="read">{section.read ?? READ[section.kind]}</p>{/if}
      </section>
    {/each}
  </article>
{:else}
  <p class="meta">Loading</p>
{/if}

<style>
  .page { display: grid; gap: var(--s8); }
  .intro { display: grid; gap: var(--s4); justify-items: start; }
  h1 { font: var(--type-heading); letter-spacing: -0.03em; max-width: 26em; }
  .findings { display: grid; gap: var(--s2); max-width: 52em; padding: var(--s4) var(--s5); border-radius: var(--r-box); background: var(--wash); }
  .findings ol { display: grid; gap: var(--s2); padding-left: 1.4em; list-style: decimal; }
  .findings li { font: var(--type-body); }
  .findings li::marker { color: var(--ink3); font: var(--type-meta); }
  .method { display: grid; gap: var(--s3); max-width: 46em; padding-top: var(--s3); color: var(--ink2); font: var(--type-small); }
  section { display: grid; gap: var(--s4); min-width: 0; }
  .said { display: grid; gap: var(--s1); max-width: 52em; }
  h2 { font: var(--type-lead); letter-spacing: -0.01em; }
  .takeaway { color: var(--ink2); font: var(--type-body); }
  .read { max-width: 60em; color: var(--ink3); font: var(--type-meta); }
  .lost { color: var(--ink2); }
</style>
