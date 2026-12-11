<!-- Prompts and the model's replies to them, as the judges labelled each: a group at a time, the prompts that bring
     the behaviour out most first or in the order they were written, each with what the judges said of the prompt
     itself, and its replies folded beneath it. -->
<script lang="ts">
  import { Expander, Meter, Segmented, Switch, Tabs } from "@stdlogits/ledger";
  import { count, percent, type Sample, type SamplesSection } from "../lib/data";

  let { section }: { section: SamplesSection } = $props();

  const PAGE = 20;
  const ALL = "all";
  let picked = $state<string>(ALL);
  let order = $state<"rate" | "written">("rate");
  let keptOnly = $state(true);
  let shown = $state(PAGE);

  const told = (s: Sample) => s.yes + s.no;
  const rate = (s: Sample) => (told(s) ? s.yes / told(s) : 0);
  const inGroup = (s: Sample) => picked === ALL || s.group === picked;
  const chosen = $derived.by(() => {
    const got = section.items.filter((s) => inGroup(s) && (!keptOnly || s.kept));
    return order === "rate" ? [...got].sort((a, b) => rate(b) - rate(a) || b.yes - a.yes) : got;
  });
  const options = $derived([
    { value: ALL, label: "All", count: count(section.items.filter((s) => !keptOnly || s.kept).length) },
    ...section.groups.map((g) => ({
      value: g.key, label: g.title, count: count(section.items.filter((s) => s.group === g.key && (!keptOnly || s.kept)).length),
    })),
  ]);
  const pooled = $derived.by(() => {
    const yes = chosen.reduce((n, s) => n + s.yes, 0);
    const all = chosen.reduce((n, s) => n + told(s), 0);
    return all ? yes / all : null;
  });
  const said = (label: boolean | null) => (label === true ? section.labels.yes : label === false ? section.labels.no : section.labels.none);
  const tag = (value: boolean | null) => (value === true ? "yes" : value === false ? "no" : "split");
  $effect(() => { void [picked, order, keptOnly]; shown = PAGE; });
</script>

<div class="samples">
  <Tabs label="Group" value={picked} onchange={(g) => { picked = g; }} {options} scroll />
  <div class="bar">
    <Segmented label="Order" value={order} onchange={(o) => { order = o; }}
      options={[{ value: "rate", label: `Most ${section.labels.yes} first` }, { value: "written", label: "As written" }]} />
    {#if section.items.some((s) => !s.kept)}
      <Switch checked={keptOnly} onchange={(on) => { keptOnly = on; }} label="Kept prompts only" hint={section.kept} />
    {/if}
  </div>
  <p class="meta">
    {count(chosen.length)} prompts{#if pooled !== null}, {percent(pooled)} of their replies told apart {section.labels.yes}{/if}
  </p>

  <ol>
    {#each chosen.slice(0, shown) as s, i (`${s.group}:${i}:${s.prompt.slice(0, 40)}`)}
      <li class:dropped={!s.kept}>
        <div class="head">
          <span class="rate num">{told(s) ? percent(rate(s)) : "–"}</span>
          <Meter value={rate(s)} label="{percent(rate(s))} {section.labels.yes}" />
          <span class="meta num">{s.yes} {section.labels.yes} · {s.no} {section.labels.no} · {s.unclear} {section.labels.none}</span>
          {#if picked === ALL}<span class="meta">{section.groups.find((g) => g.key === s.group)?.title ?? s.group}</span>{/if}
        </div>
        <p class="prompt">{s.prompt}</p>
        {#if s.note}<p class="note">{s.note}</p>{/if}
        {#if Object.keys(s.tags).length}
          <div class="tags">
            {#each Object.entries(s.tags) as [name, value] (name)}
              <span class="tag" class:off={value !== true} data-tip={section.tags[name] ?? name}>{name}: {tag(value)}</span>
            {/each}
          </div>
        {/if}
        <Expander label="{s.replies.length} replies" openLabel="Fold">
          <ul>
            {#each s.replies as r, j (j)}
              <li class:yes={r.label === true}>
                <span class="said">{said(r.label)}{#if r.extra}{" · "}{r.extra}{/if}</span>
                <p>{r.text || "(empty)"}</p>
              </li>
            {/each}
          </ul>
        </Expander>
      </li>
    {/each}
  </ol>
  {#if chosen.length > shown}
    <button type="button" class="more" onclick={() => { shown += PAGE; }}>Show {Math.min(PAGE, chosen.length - shown)} more of {count(chosen.length)}</button>
  {/if}
</div>

<style>
  .samples { display: grid; gap: var(--s4); min-width: 0; }
  .bar { display: flex; flex-wrap: wrap; align-items: center; gap: var(--s3) var(--s5); }
  ol { display: grid; gap: var(--s2); }
  ol > li { display: grid; gap: var(--s2); padding: var(--s3) var(--s4); border-radius: var(--r-box); background: var(--wash); min-width: 0; }
  ol > li.dropped { opacity: 0.6; }
  .head { display: flex; flex-wrap: wrap; align-items: center; gap: var(--s2) var(--s3); }
  .rate { font: var(--type-control); min-width: 3ch; }
  .prompt { font: var(--type-small); white-space: pre-wrap; overflow-wrap: anywhere; }
  .note { color: var(--ink3); font: var(--type-meta); overflow-wrap: anywhere; }
  .tags { display: flex; flex-wrap: wrap; gap: var(--s1); }
  .tag { padding: 1px var(--s2); border-radius: var(--r-pill); background: var(--wash2); color: var(--ink2); font: var(--type-meta); cursor: help; }
  .tag.off { color: var(--ink3); background: transparent; }
  ul { display: grid; gap: var(--s2); padding-top: var(--s2); }
  ul li { display: grid; gap: 2px; padding: var(--s2) var(--s3); border-radius: var(--r-chip); min-width: 0; }
  ul li.yes { background: color-mix(in oklch, var(--tint) 18%, var(--wash)); }
  .said { color: var(--ink3); font: var(--type-meta); }
  ul li.yes .said { color: var(--ink); }
  ul p { font: var(--type-small); color: var(--ink2); white-space: pre-wrap; overflow-wrap: anywhere; }
  .more { justify-self: start; padding: var(--s2) var(--s4); border: 0; border-radius: var(--r-pill); background: var(--wash2); font: var(--type-control); cursor: pointer; transition: background var(--fast) var(--ease), scale var(--fast) var(--ease); }
  .more:active { scale: 0.97; }
  @media (hover: hover) { .more:hover { background: var(--wash); } }
</style>
