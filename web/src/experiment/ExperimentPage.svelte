<!-- One experiment: what it is, what its run showed in words (folded), then its sections, each drawn by the
     component of its kind. The experiments made by run.py keep their own whole circuit page. -->
<script lang="ts">
  import { Expander } from "@stdlogits/ledger";
  import CircuitPage from "../circuit/CircuitPage.svelte";
  import { loadView, type View } from "../lib/data";
  import ControlView from "./ControlView.svelte";
  import GraphView from "./GraphView.svelte";
  import RankingsView from "./RankingsView.svelte";
  import RepliesView from "./RepliesView.svelte";
  import SamplesView from "./SamplesView.svelte";
  import TableView from "./TableView.svelte";

  let { name }: { name: string } = $props();

  let view = $state<View | null>(null);
  let failed = $state(false);
  $effect(() => { loadView(name).then((found) => { view = found; }, () => { failed = true; }); });

  const minutes = (seconds: number) => (seconds < 90 ? `${Math.round(seconds)} s` : `${Math.round(seconds / 60)} min`);
</script>

{#if failed}
  <p class="lost">There is no experiment named {name} in data/circuits. <a class="prose-link" href="#/">See the experiments</a>.</p>
{:else if view && view.sections[0]?.kind === "circuit"}
  <CircuitPage {name} />
{:else if view}
  <article class="page">
    <header class="intro">
      <h1>{view.title}</h1>
      <p class="meta">
        {view.name}{#if view.model}{" · "}{view.model}{/if}
        {#if view.run}{" · "}{view.run.date} · {view.run.commit.slice(0, 7)} · {view.run.gpu}, {minutes(view.run.container_seconds)},
          ${view.run.estimated_usd.toFixed(2)}{/if}
      </p>
      {#if view.about.length}
        <Expander label="What it does and what the run showed" openLabel="Fold" open={view.sections.length === 0}>
          <div class="about">{#each view.about as paragraph, i (i)}<p>{paragraph}</p>{/each}</div>
        </Expander>
      {/if}
    </header>

    {#each view.sections as section, i (i)}
      <section>
        <h2>{section.title}</h2>
        {#if section.kind === "control"}
          <ControlView {section} />
        {:else if section.kind === "rankings"}
          <RankingsView {section} slug={view.slug ?? ""} />
        {:else if section.kind === "table"}
          <TableView {section} />
        {:else if section.kind === "replies"}
          <RepliesView {section} />
        {:else if section.kind === "samples"}
          <SamplesView {section} />
        {:else if section.kind === "graph"}
          <GraphView {section} slug={view.slug ?? ""} />
        {/if}
      </section>
    {/each}
  </article>
{:else}
  <p class="meta">Loading</p>
{/if}

<style>
  .page { display: grid; gap: var(--s8); }
  .intro { display: grid; gap: var(--s3); justify-items: start; }
  h1 { font: var(--type-heading); letter-spacing: -0.03em; max-width: 30em; }
  h2 { font: var(--type-lead); letter-spacing: -0.01em; }
  section { display: grid; gap: var(--s4); min-width: 0; }
  .about { display: grid; gap: var(--s3); max-width: 46em; padding-top: var(--s3); color: var(--ink2); font: var(--type-small); }
  .lost { color: var(--ink2); }
</style>
