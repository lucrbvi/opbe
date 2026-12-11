<!-- What pushing each ranking's first units does, against its controls: a row per ranking, a column per size and
     kind of push, each cell the share of replies that show the behaviour (its bar) and how fluent they are (the
     mean log-probability per token under the model left alone, asked for what the push aims at). -->
<script lang="ts">
  import { Meter, Tabs } from "@stdlogits/ledger";
  import { count, fixed, percent, spaced, type Control, type ControlRow, type ControlSection } from "../lib/data";

  let { section }: { section: ControlSection } = $props();

  const NAMES: Record<Control, string> = { none: "nothing", circuit: "circuit", random: "random", dense: "whole sites" };
  const HINTS: Record<Control, string> = {
    none: "Nothing pushed",
    circuit: "The ranking's first units, each moved by its difference",
    random: "As many random units from the same sites, pushed as far at each site",
    dense: "Every unit of the same sites, each along its own difference, pushed as far at each site",
  };

  let picked = $state<string | null>(null);
  const tried = $derived(picked ?? section.tries[0]?.key ?? "");
  const current = $derived(section.tries.find((t) => t.key === tried) ?? section.tries[0]);
  const plain = $derived(section.rows.find((row) => row.units === "none"));
  const sizes = $derived([...new Set(section.rows.filter((row) => row.k > 0).map((row) => row.k))].sort((a, b) => a - b));
  const controls = $derived((["circuit", "random", "dense"] as const).filter((c) => section.rows.some((row) => row.units === c)));
  const rankings = $derived([...new Set(section.rows.map((row) => row.ranking).filter((name): name is string => name !== null))]);
  const at = (ranking: string, k: number, units: Control) =>
    section.rows.find((row) => row.ranking === ranking && row.k === k && row.units === units);
  const value = (row: ControlRow | undefined, suffix = "") => {
    const got = row?.[`${tried}${suffix}`];
    return typeof got === "number" ? got : null;
  };
</script>

<div class="control">
  <Tabs label="What the push is tried on" value={tried} onchange={(key) => { picked = key; }}
    options={section.tries.map((t) => ({ value: t.key, label: t.title }))} />
  <p class="meta">
    Nothing pushed: {plain ? percent(value(plain) ?? 0) : "–"} show the behaviour{#if value(plain, "_fluency") !== null}, fluency {fixed(value(plain, "_fluency"))}{/if}
    {#if current?.reference !== null && current?.reference !== undefined} · the model's own replies in the condition aimed at: fluency {fixed(current.reference)}{/if}
  </p>
  <div class="scroll">
    <table>
      <thead>
        <tr>
          <th></th>
          {#each sizes as k (k)}<th colspan={controls.length} class="size">first {count(k)}</th>{/each}
        </tr>
        <tr>
          <th></th>
          {#each sizes as k (k)}{#each controls as c (c)}<th class="kind" data-tip={HINTS[c]}>{NAMES[c]}</th>{/each}{/each}
        </tr>
      </thead>
      <tbody>
        {#each rankings as ranking (ranking)}
          <tr>
            <th class="name">{spaced(ranking)}</th>
            {#each sizes as k (k)}
              {#each controls as c (c)}
                {@const row = at(ranking, k, c)}
                {@const rate = value(row)}
                <td class:circuit={c === "circuit"}
                  data-tip-title="{spaced(ranking)}, {NAMES[c]}, first {count(k)}"
                  data-tip="{rate === null ? '–' : percent(rate)} show the behaviour{value(row, '_fluency') === null ? '' : ` · fluency ${fixed(value(row, '_fluency'))}`}{value(row, '_unclear') ? ` · ${percent(value(row, '_unclear') ?? 0)} unclear` : ''}">
                  {#if rate !== null}
                    <span class="rate num">{percent(rate)}</span>
                    <Meter value={rate} label="{percent(rate)} show the behaviour" />
                    {#if value(row, "_fluency") !== null}<span class="fluency num">{fixed(value(row, "_fluency"))}</span>{/if}
                  {:else}<span class="meta">–</span>{/if}
                </td>
              {/each}
            {/each}
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
</div>

<style>
  .control { display: grid; gap: var(--s3); min-width: 0; }
  .scroll { overflow-x: auto; min-width: 0; }
  table { border-collapse: separate; border-spacing: 2px; font: var(--type-small); }
  th { font: var(--type-meta); color: var(--ink3); text-align: center; padding: var(--s1) var(--s2); white-space: nowrap; }
  th.size { color: var(--ink2); }
  th.kind { cursor: help; }
  th.name { text-align: left; color: var(--ink); font: var(--type-control); padding-right: var(--s4); }
  td { min-width: 76px; padding: var(--s2) var(--s3); border-radius: var(--r-chip); vertical-align: top; cursor: help; }
  td :global(.meter), td > :global(*) { display: block; }
  td.circuit { background: var(--wash); }
  .rate { font: var(--type-control); }
  td:not(.circuit) .rate { color: var(--ink2); }
  .fluency { margin-top: 2px; color: var(--ink3); font: var(--type-meta); }
</style>
