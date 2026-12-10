<!-- Numbers by row and column. Shaded, a cell is filled with the tint as far as its value goes from 0 to 1. -->
<script lang="ts">
  import { spaced, type TableSection } from "../lib/data";

  let { section }: { section: TableSection } = $props();

  const shown = (value: number | null) =>
    value === null ? "–" : Number.isInteger(value) ? value.toLocaleString("en-US") : value.toFixed(2).replace("-", "−");
  const fill = (value: number | null) =>
    section.shade && value !== null ? `color-mix(in oklch, var(--tint) ${Math.round(Math.max(0, Math.min(1, value)) * 40)}%, var(--wash))` : undefined;
</script>

<div class="scroll">
  <table>
    <thead>
      <tr><th></th>{#each section.columns as column (column)}<th>{column.replaceAll("_", " ")}</th>{/each}</tr>
    </thead>
    <tbody>
      {#each section.rows as row (row.name)}
        <tr>
          <th class="name">{spaced(row.name)}</th>
          {#each row.cells as value, i (i)}<td class="num" style:background={fill(value)}>{shown(value)}</td>{/each}
        </tr>
      {/each}
    </tbody>
  </table>
</div>

<style>
  .scroll { overflow-x: auto; min-width: 0; }
  table { border-collapse: separate; border-spacing: 2px; font: var(--type-small); }
  th { padding: var(--s1) var(--s3); color: var(--ink3); font: var(--type-meta); text-align: center; white-space: nowrap; }
  th.name { padding-right: var(--s4); color: var(--ink); font: var(--type-control); text-align: left; }
  td { min-width: 64px; padding: var(--s2) var(--s3); border-radius: var(--r-chip); background: var(--wash); text-align: center; transition: background var(--glide) var(--ease); }
</style>
