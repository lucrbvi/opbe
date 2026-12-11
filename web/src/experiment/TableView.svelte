<!-- Numbers by row and column, each column written in its own format. A share is shaded with the tint as far as it
     goes from 0 to 1; a value with an interval shows the interval beneath it. -->
<script lang="ts">
  import { formatted, parts, type Cell, type Column, type TableSection } from "../lib/data";

  let { section }: { section: TableSection } = $props();

  const fill = (cell: Cell, column: Column) => {
    const { value } = parts(cell);
    if (column.format !== "percent" || typeof value !== "number") return undefined;
    return `color-mix(in oklch, var(--tint) ${Math.round(Math.max(0, Math.min(1, value)) * 40)}%, var(--wash))`;
  };
</script>

<div class="scroll">
  <table>
    <thead>
      <tr>
        <th></th>
        {#each section.columns as column, i (i)}
          <th class:hinted={column.hint} data-tip={column.hint || undefined}>{column.label}</th>
        {/each}
      </tr>
    </thead>
    <tbody>
      {#each section.rows as row (row.name)}
        <tr>
          <th class="name">{row.name}</th>
          {#each row.cells as cell, i (i)}
            {@const column = section.columns[i]}
            {@const { value, low, high } = parts(cell)}
            <td class="num" style:background={fill(cell, column)}>
              {formatted(value, column.format, column.unit, column.digits)}
              {#if low !== null && high !== null}<span class="interval">{formatted(low, column.format, column.unit, column.digits)} to {formatted(high, column.format, column.unit, column.digits)}</span>{/if}
            </td>
          {/each}
        </tr>
      {/each}
    </tbody>
  </table>
</div>

<style>
  .scroll { overflow-x: auto; min-width: 0; }
  table { border-collapse: separate; border-spacing: 2px; font: var(--type-small); }
  th { padding: var(--s1) var(--s3); color: var(--ink3); font: var(--type-meta); text-align: center; vertical-align: bottom; }
  th.hinted { cursor: help; }
  th.name { padding-right: var(--s4); color: var(--ink); font: var(--type-control); text-align: left; vertical-align: middle; white-space: nowrap; }
  td { min-width: 72px; padding: var(--s2) var(--s3); border-radius: var(--r-chip); background: var(--wash); text-align: center; white-space: nowrap; transition: background var(--glide) var(--ease); }
  .interval { display: block; color: var(--ink3); font: var(--type-meta); }
</style>
