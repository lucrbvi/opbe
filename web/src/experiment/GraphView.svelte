<!-- Units as a graph, layer by layer from left to right: an edge runs from a source to the unit it moves, as wide as
     it moves it (to first order), dashed where it lowers it. A node is as large as the units it feeds, filled where
     it is among the circuit's first units by grad and hollow otherwise. Hovering a node lights its edges; choosing
     it shows its labels, what feeds it and what it feeds. -->
<script lang="ts">
  import { depthColor, fixed, pole, type GraphNode, type GraphSection } from "../lib/data";
  import { theme } from "../lib/theme";
  import UnitLine from "./UnitLine.svelte";

  let { section, slug }: { section: GraphSection; slug: string } = $props();

  const STEP = 22;
  const PAD = { top: 16, bottom: 28, side: 24 };
  let width = $state(0);
  let hovered = $state<number | null>(null);
  let picked = $state<number | null>(null);
  const chosen = $derived(picked ?? section.targets[0]?.target ?? section.nodes[0].unit);

  const byUnit = $derived(new Map(section.nodes.map((node) => [node.unit, node])));
  const targets = $derived(new Map(section.targets.map((t) => [t.target, t])));
  const feeds = $derived.by(() => {
    const out = new Map<number, number>();
    for (const e of section.edges) out.set(e.source, (out.get(e.source) ?? 0) + 1);
    return out;
  });
  const strongest = $derived(Math.max(1e-9, ...section.edges.map((e) => Math.abs(e.edge))));

  /** Each layer's nodes, attention neurons then MLP neurons, centred in their column. */
  const columns = $derived.by(() => {
    const out = new Map<number, GraphNode[]>();
    for (const node of [...section.nodes].sort((a, b) => (a.kind === b.kind ? a.neuron - b.neuron : a.kind === "attn" ? -1 : 1))) {
      out.set(node.layer, [...(out.get(node.layer) ?? []), node]);
    }
    return out;
  });
  const tallest = $derived(Math.max(...[...columns.values()].map((c) => c.length)));
  const height = $derived(PAD.top + tallest * STEP + PAD.bottom);
  const span = $derived(Math.max(1, width - 2 * PAD.side));
  /** The layers that hold a node, evenly spaced: the graph's own depth, the real layer under each column. */
  const present = $derived([...columns.keys()].sort((a, b) => a - b));
  const xOf = (layer: number) => PAD.side + (present.indexOf(layer) / Math.max(1, present.length - 1)) * span;
  const shift = $derived(Math.min(8, span / Math.max(1, present.length - 1) / 4));

  const place = $derived.by(() => {
    const out = new Map<number, { x: number; y: number; r: number }>();
    for (const [layer, nodes] of columns) {
      nodes.forEach((node, i) => {
        const role = targets.get(node.unit)?.level === 1 ? 7 : targets.has(node.unit) ? 5.5 : 3.5;
        out.set(node.unit, {
          x: xOf(layer) + (node.kind === "attn" ? -shift : shift),
          y: PAD.top + (tallest * STEP) / 2 + (i - (nodes.length - 1) / 2) * STEP,
          r: Math.min(11, Math.max(role, 3.5 + 1.6 * Math.sqrt(feeds.get(node.unit) ?? 0))),
        });
      });
    }
    return out;
  });
  const path = (from: { x: number; y: number }, to: { x: number; y: number }) => {
    const bend = Math.max(12, (to.x - from.x) / 2);
    return `M${from.x},${from.y} C${from.x + bend},${from.y} ${to.x - bend},${to.y} ${to.x},${to.y}`;
  };
  const focus = $derived(hovered ?? chosen);
  const near = (e: { source: number; target: number }) => e.source === focus || e.target === focus;
  const linked = $derived(new Set(section.edges.filter(near).flatMap((e) => [e.source, e.target])));

  const node = $derived(byUnit.get(chosen)!);
  const asTarget = $derived(targets.get(chosen));
  const incoming = $derived(section.edges.filter((e) => e.target === chosen).sort((a, b) => Math.abs(b.edge) - Math.abs(a.edge)));
  const outgoing = $derived(section.edges.filter((e) => e.source === chosen).sort((a, b) => Math.abs(b.edge) - Math.abs(a.edge)));
  const sideOf = (n: GraphNode) => pole({ on: n.delta, off: 0 }).side;
  const color = (layer: number) => { void theme.mode; return depthColor(layer, section.layers); };
</script>

<div class="graph">
  <div class="canvas" bind:clientWidth={width}>
    {#if width}
      <svg {width} {height} role="group" aria-label="The units and the edges between them">
        {#each present as layer (layer)}
          <text class="axis" x={xOf(layer)} y={height - 8}>{layer}</text>
        {/each}
        {#each section.edges as e, i (i)}
          {@const from = place.get(e.source)}
          {@const to = place.get(e.target)}
          {#if from && to}
            <path d={path(from, to)} class="edge" class:lit={near(e)} class:dim={!near(e)} class:down={e.edge < 0}
              style:stroke={color(byUnit.get(e.source)!.layer)} stroke-width={0.6 + 4 * Math.sqrt(Math.abs(e.edge) / strongest)}
              data-tip-title="Edge {fixed(e.edge, 3)}" data-tip="{e.edge < 0 ? 'Lowers' : 'Raises'} its target, to first order" />
          {/if}
        {/each}
        {#each section.nodes as n (n.unit)}
          {@const at = place.get(n.unit)!}
          {@const fill = color(n.layer)}
          <g class="node" class:dim={!linked.has(n.unit) && n.unit !== focus} class:chosen={n.unit === chosen}
            role="button" tabindex="0" aria-label="L{n.layer} {n.kind} {n.neuron}"
            onpointerenter={() => { hovered = n.unit; }} onpointerleave={() => { hovered = null; }}
            onclick={() => { picked = n.unit; }} onkeydown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); picked = n.unit; } }}
            data-tip-title="L{n.layer}·{n.kind === 'mlp' ? 'n' : 'a'}{n.neuron}" data-tip={n.labels?.[sideOf(n)]?.fires ?? "No label"}>
            {#if n.unit === chosen}<circle class="halo" cx={at.x} cy={at.y} r={at.r + 5} />{/if}
            {#if n.kind === "mlp"}
              <circle cx={at.x} cy={at.y} r={at.r} style:fill={n.in_reply_grad ? fill : "var(--paper)"} style:stroke={fill} stroke-width="1.6" />
            {:else}
              <rect x={at.x - at.r * 0.9} y={at.y - at.r * 0.9} width={at.r * 1.8} height={at.r * 1.8} rx={at.r * 0.45}
                style:fill={n.in_reply_grad ? fill : "var(--paper)"} style:stroke={fill} stroke-width="1.6" />
            {/if}
          </g>
        {/each}
      </svg>
    {/if}
    <p class="meta legend">Layers that hold a unit, from left to right · dot: MLP neuron, tile: attention neuron · size: how many units it feeds · filled: among the circuit's first 1,000 by grad · dashed: lowers its target</p>
  </div>

  {#if node}
    <aside>
      <UnitLine unit={node} layers={section.layers} {slug} side={sideOf(node)} value="δ {fixed(node.delta)}" hint="Its difference between French and English replies" />
      <dl class="labels">
        {#each ["plus", "minus"] as const as side (side)}
          {@const label = node.labels?.[side]}
          {#if label}
            <div><dt class="head">{side === "plus" ? "Positive side" : "Negative side"}{side === sideOf(node) ? ", moved by French" : ""}</dt>
              <dd><span class="meta">Fires on</span> {label.fires}</dd><dd><span class="meta">Writes</span> {label.writes}</dd></div>
          {/if}
        {/each}
      </dl>
      {#if asTarget}
        <div class="facts num">
          <span data-tip="Sources whose edges, strongest first, make half of all its edges by size">half the edges: {asTarget.sources_for_half.toLocaleString("en-US")} sources</span>
          <span data-tip="Of its first 100 sources, the share among the reply circuit's first 1,000 units by grad">{Math.round(asTarget.in_reply_grad * 100)}% of its first 100 sources in the circuit</span>
          {#each [["10", asTarget.pushed_10], ["100", asTarget.pushed_100]] as const as [n, check] (n)}
            {#if check}<span data-tip="Its first {n} sources pushed together on English replies: what their edges add up to, then how far it really moved">first {n} pushed: predicted {fixed(check.predicted)}, measured {fixed(check.measured)}</span>{/if}
          {/each}
        </div>
      {/if}
      {#each [["Fed by", incoming, "source"], ["Feeds", outgoing, "target"]] as const as [title, list, end] (title)}
        {#if list.length}
          <p class="head">{title}</p>
          <ul>
            {#each list as e, i (i)}
              {@const other = byUnit.get(e[end])}
              {#if other}
                <li><button type="button" onclick={() => { picked = other.unit; }} onpointerenter={() => { hovered = other.unit; }} onpointerleave={() => { hovered = null; }}>
                  <UnitLine unit={other} layers={section.layers} {slug} side={sideOf(other)} value={fixed(e.edge, 3)} hint="The edge" />
                </button></li>
              {/if}
            {/each}
          </ul>
        {/if}
      {/each}
    </aside>
  {/if}
</div>

<style>
  .graph { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--s5); min-width: 0; }
  @media (min-width: 1100px) { .graph { grid-template-columns: minmax(0, 1fr) 380px; } }
  .canvas { display: grid; gap: var(--s2); align-self: start; align-content: start; min-width: 0; padding: var(--s3); border-radius: var(--r-box); background: var(--wash); }
  svg { display: block; overflow: visible; }
  .axis { fill: var(--ink3); font: var(--type-meta); text-anchor: middle; }
  .edge { fill: none; opacity: 0.38; transition: opacity var(--fast) var(--ease); }
  .edge.down { stroke-dasharray: 4 3; }
  .edge.lit { opacity: 0.95; }
  .edge.dim { opacity: 0.07; }
  .node { cursor: pointer; transition: opacity var(--fast) var(--ease); }
  .node.dim { opacity: 0.3; }
  .node:focus { outline: none; }
  .node:focus-visible .halo, .halo { fill: color-mix(in oklch, var(--ink) 12%, transparent); }
  .legend { max-width: 60em; }
  aside { display: grid; gap: var(--s3); align-content: start; min-width: 0; }
  .labels { display: grid; gap: var(--s2); }
  .labels div { display: grid; gap: 2px; padding: var(--s3); border-radius: var(--r-box); background: var(--wash); font: var(--type-small); }
  .facts { display: grid; gap: 2px; color: var(--ink2); font: var(--type-small); }
  .facts span { cursor: help; }
  ul { display: grid; gap: 2px; }
  li button { width: 100%; padding: var(--s1) var(--s2); border: 0; border-radius: var(--r-chip); background: none; text-align: left; cursor: pointer; transition: background var(--fast) var(--ease); }
  @media (hover: hover) { li button:hover { background: var(--wash); } }
</style>
