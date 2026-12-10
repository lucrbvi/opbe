<!-- The whole model as a field of cells, a column per layer from violet to cyan: attention neurons above, MLP
     neurons below, each cell a unit in index order, lit where the unit is among the circuit's first k. The bar
     over a column counts its lit units. A column is a button that chooses its layer. -->
<script lang="ts">
  import { count, depthColor, type Kind, type Site } from "../lib/data";
  import { theme } from "../lib/theme";

  let { sites, layers, ranks, k, layer, onlayer }: {
    sites: Site[];
    layers: number;
    ranks: Int32Array;
    k: number;
    layer: number | null;
    onlayer: (layer: number | null) => void;
  } = $props();

  const GAP = 2;
  const BAND = 8;
  let width = $state(0);
  let canvas = $state<HTMLCanvasElement>();
  let probe = $state<HTMLElement>();

  const widest = (kind: Kind) => Math.max(0, ...sites.filter((site) => site.kind === kind).map((site) => site.width));
  const block = $derived(Math.max(1, Math.floor(width / layers) - GAP));
  const cell = $derived(Math.max(1, Math.min(12, Math.floor(Math.sqrt((block * 360) / Math.max(widest("mlp"), 1))))));
  const columns = $derived(Math.max(1, Math.floor(block / cell)));
  const attnHeight = $derived(Math.ceil(widest("attn") / columns) * cell);
  const height = $derived(attnHeight + (attnHeight ? BAND : 0) + Math.ceil(widest("mlp") / columns) * cell);

  /** Each site's units among the first k. */
  const lit = $derived(sites.map((site) => {
    const found: number[] = [];
    for (let n = 0; n < site.width; n++) if (Math.abs(ranks[site.start + n]) <= k) found.push(n);
    return found;
  }));
  const perLayer = $derived.by(() => {
    const out = Array.from({ length: layers }, () => ({ attn: 0, mlp: 0 }));
    sites.forEach((site, i) => { out[site.layer][site.kind] = lit[i].length; });
    return out;
  });
  const most = $derived(Math.max(1, ...perLayer.map((n) => n.attn + n.mlp)));

  $effect(() => {
    void theme.mode;
    if (!canvas || !probe || !width) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ink = canvas.getContext("2d")!;
    ink.scale(ratio, ratio);
    const dot = Math.max(cell, 2);
    sites.forEach((site, i) => {
      probe!.style.background = depthColor(site.layer, layers);
      ink.fillStyle = getComputedStyle(probe!).backgroundColor;
      const left = site.layer * (width / layers) + GAP / 2;
      const top = site.kind === "attn" ? 0 : attnHeight + (attnHeight ? BAND : 0);
      ink.globalAlpha = 0.1;
      ink.fillRect(left, top, columns * cell, Math.ceil(site.width / columns) * cell);
      ink.globalAlpha = 1;
      for (const n of lit[i]) {
        ink.fillRect(left + (n % columns) * cell - (dot - cell) / 2, top + Math.floor(n / columns) * cell - (dot - cell) / 2, dot, dot);
      }
    });
  });
</script>

<div class="field" bind:clientWidth={width} style:--count={layers}>
  <i class="probe" bind:this={probe}></i>
  <div class="columns">
    {#each perLayer as n, l (l)}
      <button type="button" class:chosen={layer === l} aria-pressed={layer === l} aria-label="Layer {l}"
        data-tip-title="L{l}" data-tip="{count(n.mlp)} MLP neurons, {count(n.attn)} attention neurons"
        onclick={() => onlayer(layer === l ? null : l)}>
        <span class="count"><i style:height="{((n.attn + n.mlp) / most) * 100}%" style:background={depthColor(l, layers)}></i></span>
        <span class="cells" style:height="{height}px"></span>
        <span class="meta">{l}</span>
      </button>
    {/each}
  </div>
  <canvas bind:this={canvas} style:height="{height}px" aria-hidden="true"></canvas>
</div>

<style>
  .field { position: relative; min-width: 0; }
  .probe { position: absolute; width: 0; height: 0; visibility: hidden; }
  .columns { display: grid; grid-template-columns: repeat(var(--count), minmax(0, 1fr)); }
  button { display: grid; justify-items: stretch; gap: var(--s2); padding: var(--s2) 1px; border: 0; border-radius: var(--r-col); background: none; cursor: pointer; transition: background var(--fast) var(--ease); }
  button.chosen { background: var(--wash2); }
  @media (hover: hover) { button:not(.chosen):hover { background: var(--wash); } }
  .count { display: flex; align-items: flex-end; justify-content: center; height: 48px; }
  .count i { width: 62%; min-height: 1px; border-radius: 2px; transition: height var(--glide) var(--ease); }
  .meta { text-align: center; }
  canvas { position: absolute; left: 0; top: calc(48px + var(--s2) * 2); width: 100%; pointer-events: none; }
  @media (max-width: 720px) { .meta { visibility: hidden; } }
</style>
