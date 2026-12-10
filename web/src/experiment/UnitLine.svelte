<!-- A unit on one line, as Neuron Lens shows it: its mark in its layer's colour, its ID linking to its page there,
     and its label for the side the behaviour acts on. -->
<script lang="ts">
  import { LabelText } from "@stdlogits/ledger";
  import UnitMark from "../circuit/UnitMark.svelte";
  import { depthColor, unitHref, unitId, type Kind, type Labels } from "../lib/data";

  let { unit, layers, slug, side, value, hint }: {
    unit: { layer: number; kind: Kind; neuron: number; labels: Labels | null };
    layers: number;
    slug: string;
    side: "plus" | "minus";
    value?: string;
    hint?: string;
  } = $props();

  const label = $derived(unit.labels?.[side]);
</script>

<span class="line">
  <a class="id" href={unitHref(slug, unit)} target="_blank" rel="noreferrer">
    <UnitMark kind={unit.kind} color={depthColor(unit.layer, layers)} />{unitId(unit)}<span class="side">{side === "plus" ? "+" : "−"}</span>
  </a>
  <span class="label" data-tip-title={label ? "Writes" : undefined} data-tip={label?.writes}>
    {#if label}<LabelText text={label.fires} />{:else}<span class="meta">No label</span>{/if}
  </span>
  {#if value !== undefined}<span class="value num" data-tip={hint}>{value}</span>{/if}
</span>

<style>
  .line { display: grid; grid-template-columns: 132px minmax(0, 1fr) auto; align-items: baseline; gap: var(--s3); font: var(--type-small); }
  .id { display: flex; align-items: center; gap: var(--s1); font: 600 14px/20px var(--display); white-space: nowrap; }
  .side { color: var(--ink3); font: var(--type-meta); }
  .label { color: var(--ink2); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .value { color: var(--ink3); font: var(--type-meta); }
</style>
