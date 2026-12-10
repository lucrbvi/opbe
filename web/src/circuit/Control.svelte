<!-- What pushing the circuit does on held-out prompts, at each size tested: the share of replies that show the
     behaviour, for the circuit's first units (tinted) and for as many random units from the same sites (grey). -->
<script lang="ts">
  import { count, percent, type CurveRow } from "../lib/data";

  let { curve, k }: { curve: CurveRow[]; k: number } = $props();

  const PANELS = [
    { key: "on", title: "Pushed on", sub: "under the baseline prompt, the behaviour should appear" },
    { key: "off", title: "Pushed off", sub: "under the eliciting prompt, it should go" },
    { key: "natural_off", title: "Pushed off, natural", sub: "where the prompt itself brings it out, with no system prompt" },
  ] as const;
  const sizes = $derived([...new Set(curve.map((row) => row.k))]);
  const at = (size: number, units: CurveRow["units"]) => curve.find((row) => row.k === size && row.units === units);
</script>

<div class="panels">
  {#each PANELS as panel (panel.key)}
    <figure>
      <figcaption><span class="title">{panel.title}</span><span class="meta">{panel.sub}</span></figcaption>
      <div class="bars">
        {#each sizes as size (size)}
          {@const plain = at(size, "none")}
          {@const circuit = at(size, "circuit")}
          {@const random = at(size, "random")}
          <div class="group" class:chosen={size === k}>
            <div class="pair">
              {#if plain}
                <i class="plain" style:height="{plain[panel.key] * 100}%" data-tip-title="Nothing pushed" data-tip={percent(plain[panel.key])}></i>
              {/if}
              {#if circuit}
                <i class="circuit" style:height="{circuit[panel.key] * 100}%" data-tip-title="First {count(size)} units" data-tip={percent(circuit[panel.key])}></i>
              {/if}
              {#if random}
                <i class="random" style:height="{random[panel.key] * 100}%" data-tip-title="{count(size)} random units" data-tip={percent(random[panel.key])}></i>
              {/if}
            </div>
            <span class="value num">{percent((circuit ?? plain)![panel.key])}</span>
            <span class="meta">{size ? count(size) : "none"}</span>
          </div>
        {/each}
      </div>
    </figure>
  {/each}
</div>

<style>
  .panels { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: var(--s2); }
  figure { display: grid; gap: var(--s4); padding: var(--s4) var(--s5) var(--s3); border-radius: var(--r-box); background: var(--wash); }
  figcaption { display: grid; gap: 2px; }
  .title { font: var(--type-label); }
  .bars { display: flex; gap: var(--s1); }
  .group { flex: 1; display: grid; justify-items: center; gap: var(--s1); padding: var(--s2) 0; border-radius: var(--r-col); }
  .group.chosen { background: var(--wash2); }
  .pair { display: flex; align-items: flex-end; justify-content: center; gap: 3px; height: 96px; width: 100%; }
  .pair i { width: 30%; max-width: 20px; min-height: 2px; border-radius: 3px; transition: height var(--glide) var(--ease); }
  .circuit { background: var(--tint); }
  .random, .plain { background: color-mix(in oklch, var(--ink3) 45%, transparent); }
  .value { font: var(--type-control); }
</style>
