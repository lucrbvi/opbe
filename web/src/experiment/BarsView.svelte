<!-- One number per row as a bar from zero, its value at the end and its interval, if it has one, as a darker line
     across the bar's end. Every bar shares one scale, from zero to the largest value or interval end. -->
<script lang="ts">
  import { formatted, parts, type BarsSection } from "../lib/data";

  let { section }: { section: BarsSection } = $props();

  const rows = $derived(section.rows.map((row) => ({ name: row.name, ...parts(row.value) })));
  const top = $derived(Math.max(1e-12, ...rows.flatMap((row) => [Number(row.value) || 0, row.high ?? 0])));
  const at = (value: number) => `${(Math.max(0, value) / top) * 100}%`;
  const say = (value: number | boolean | null) => formatted(value, section.format, section.unit, section.digits);
</script>

<ul class="bars">
  {#each rows as row (row.name)}
    {@const value = typeof row.value === "number" ? row.value : null}
    <li>
      <span class="name">{row.name}</span>
      <span class="track" data-tip-title={row.name}
        data-tip="{say(value)}{row.low !== null && row.high !== null ? `, from ${say(row.low)} to ${say(row.high)}` : ''}">
        {#if value !== null}<i class="bar" style:width={at(value)}></i>{/if}
        {#if row.low !== null && row.high !== null}
          <i class="interval" style:left={at(row.low)} style:width="calc({at(row.high)} - {at(row.low)})"></i>
        {/if}
      </span>
      <span class="value num">
        {say(value)}
        {#if row.low !== null && row.high !== null}<span class="meta">{say(row.low)} to {say(row.high)}</span>{/if}
      </span>
    </li>
  {/each}
</ul>

<style>
  .bars { display: grid; gap: var(--s1); max-width: 920px; }
  li { display: grid; grid-template-columns: minmax(120px, 220px) minmax(80px, 1fr) minmax(64px, auto); align-items: center; gap: var(--s3); font: var(--type-small); }
  .name { color: var(--ink); font: var(--type-control); overflow-wrap: anywhere; }
  .track { position: relative; height: 20px; border-radius: var(--r-chip); background: var(--wash); cursor: help; }
  .bar { position: absolute; inset: 0 auto 0 0; border-radius: var(--r-chip); background: color-mix(in oklch, var(--tint) 55%, var(--wash)); transition: width var(--glide) var(--ease); }
  .interval { position: absolute; top: 8px; height: 4px; border-radius: 2px; background: color-mix(in oklch, var(--ink) 55%, transparent); }
  .value { display: flex; gap: var(--s2); align-items: baseline; white-space: nowrap; }
  @media (max-width: 640px) { li { grid-template-columns: minmax(0, 1fr) auto; } .track { grid-column: 1 / -1; grid-row: 2; } }
</style>
