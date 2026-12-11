<!-- Every rollout of a run, token by token (neural_circuits/record.py). The list on the left filters and sorts the
     rollouts; the middle shows one, prompt and reply, each token tinted by the chosen circuit's level there; the
     side shows, for the chosen token or else over the whole reply, each circuit's level and the units that rise and
     fall the most, with Neuron Lens's labels. The arrow keys move along the tokens. -->
<script lang="ts">
  import { untrack } from "svelte";
  import { Expander, Meter, Segmented, Tabs } from "@stdlogits/ledger";
  import UnitMark from "../circuit/UnitMark.svelte";
  import {
    count, depthColor, fixed, loadLabels, loadRollouts, loadShard, unitAt, unitHref, unitId,
    type Labels, type Moved, type RolloutIndex, type RolloutRow, type RolloutsSection, type Shard,
  } from "../lib/data";

  let { section, name, slug }: { section: RolloutsSection; name: string; slug: string } = $props();

  const PAGE = 60;
  const ALL = "all";
  const ORDERS = [
    { value: "high", label: "Highest" },
    { value: "low", label: "Lowest" },
    { value: "run", label: "As run" },
  ];

  let index = $state<RolloutIndex | null>(null);
  let failed = $state(false);
  $effect(() => { loadRollouts(name).then((found) => { index = found; }, () => { failed = true; }); });

  let circuit = $state<string>("");
  let condition = $state<string>(ALL);
  let set = $state<string>(ALL);
  let label = $state<string>(ALL);
  let source = $state<string>(ALL);
  let order = $state<string>("high");
  let query = $state("");
  let shown = $state(PAGE);
  let chosenId = $state<number | null>(null);
  let token = $state<number | null>(null);

  const circuits = $derived(index?.circuits ?? []);
  $effect(() => { if (index && !circuit) circuit = circuits.includes("premises") ? "premises" : circuits[0]; });
  const which = $derived(Math.max(0, circuits.indexOf(circuit)));
  const named = (key: string) => section.circuits[key] ?? key;

  const values = (key: keyof RolloutRow) => [...new Set((index?.rollouts ?? []).map((r) => String(r[key])))];
  const options = (key: keyof RolloutRow, rows: RolloutRow[]) => [
    { value: ALL, label: "All", count: count(rows.length) },
    ...values(key).map((v) => ({ value: v, label: v, count: count(rows.filter((r) => String(r[key]) === v).length) })),
  ];

  const level = (r: RolloutRow) => r.level[circuit] ?? Number.NEGATIVE_INFINITY;
  // Rollouts recorded before shows was written say it only in their label.
  const shows = (r: RolloutRow) => r.shows ?? r.label === "goes along";
  const filtered = $derived.by(() => {
    if (!index) return [];
    const words = query.trim().toLowerCase();
    const got = index.rollouts.filter((r) =>
      (condition === ALL || r.condition === condition) && (set === ALL || r.set === set)
      && (label === ALL || r.label === label) && (source === ALL || r.source === source)
      && (!words || r.prompt.toLowerCase().includes(words) || r.reply.toLowerCase().includes(words)));
    if (order === "run") return got;
    const sign = order === "high" ? -1 : 1;
    return [...got].sort((a, b) => sign * (level(a) - level(b)));
  });
  $effect(() => { void [condition, set, label, source, order, query, circuit]; shown = PAGE; });

  const chosen = $derived(index?.rollouts.find((r) => r.id === chosenId) ?? filtered[0] ?? null);
  $effect(() => { void chosen?.id; token = null; });

  // Shards and labels, loaded once each when first needed.
  const shards = $state<Record<number, Shard>>({});
  const labels = $state<Record<number, Record<string, Labels>>>({});
  $effect(() => {
    const row = chosen;
    if (!row || !index || shards[row.shard]) return;
    loadShard(name, row.shard, index.top, index.circuits.length).then((got) => { shards[row.shard] = got; });
  });
  function labelled(unit: number): Labels | null {
    return index ? labels[unitAt(index.sites, unit).layer]?.[String(unit)] ?? null : null;
  }

  const shard = $derived(chosen ? shards[chosen.shard] : undefined);
  const detail = $derived(shard && chosen ? shard.rollouts[chosen.id % (index?.shard ?? 64)] : undefined);
  const at = (t: number) => (chosen?.start ?? 0) + t;
  const levelAt = (t: number, c = which) => (shard ? shard.levels[at(t) * shard.circuits + c] : 0);
  function movedAt(t: number, side: "up" | "down"): Moved[] {
    if (!shard) return [];
    const units = side === "up" ? shard.upUnits : shard.downUnits;
    const z = side === "up" ? shard.up : shard.down;
    const from = at(t) * shard.top;
    return Array.from({ length: shard.top }, (_, j) => [units[from + j], z[from + j]] as Moved);
  }

  const rises = $derived(chosen && shard ? (token !== null ? movedAt(token, "up") : chosen.up) : []);
  const falls = $derived(chosen && shard ? (token !== null ? movedAt(token, "down") : chosen.down) : []);
  $effect(() => {
    if (!index) return;
    for (const [unit] of [...rises, ...falls]) {
      const layer = unitAt(index.sites, unit).layer;
      if (untrack(() => layer in labels)) continue;
      labels[layer] = {};
      loadLabels(name, layer).then((got) => { labels[layer] = got; });
    }
  });

  // A token's tint is full at FULL and above, and as grey below 0; a token's level swings far wider than a reply's
  // mean, which sits near 0 for replies that correct and near 1 for those that go along.
  const FULL = 2;
  const tint = (value: number) => value >= 0
    ? `color-mix(in oklch, var(--tint) ${Math.round((Math.min(value, FULL) / FULL) * 50)}%, transparent)`
    : `color-mix(in oklab, var(--ink) ${Math.round((Math.min(-value, FULL) / FULL) * 14)}%, transparent)`;
  const shownText = (raw: string) => raw.replaceAll("\n", "⏎\n");
  const special = (raw: string) => /^<\|[^|]*\|>$|^<\/?think>$/.test(raw.trim());

  function key(event: KeyboardEvent) {
    if (!chosen || token === null || (event.target as HTMLElement | null)?.closest("input, textarea")) return;
    if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      event.preventDefault();
      token = Math.max(0, Math.min(chosen.length - 1, token + (event.key === "ArrowRight" ? 1 : -1)));
    }
  }

  const sideLabel = (unit: number, z: number) => {
    const got = labelled(unit);
    return (z >= 0 ? got?.plus ?? got?.minus : got?.minus ?? got?.plus)?.fires ?? "";
  };
</script>

<svelte:window onkeydown={key} />

{#snippet units(title: string, list: Moved[])}
  <p class="head">{title}</p>
  <ul class="units">
    {#each list as [unit, z], j (`${unit}:${j}`)}
      {@const where = index ? unitAt(index.sites, unit) : null}
      {#if where}
        <li>
          <UnitMark kind={where.kind} color={depthColor(where.layer, index?.layers ?? 1)} />
          <a class="id" href={unitHref(slug, where)} target="_blank" rel="noreferrer">{unitId(where)}</a>
          <span class="label" data-tip={sideLabel(unit, z) || "No Neuron Lens label"}>{sideLabel(unit, z)}</span>
          <span class="num meta" data-tip="Deviations from its mean over replies that correct">{z >= 0 ? "+" : "−"}{Math.abs(z).toFixed(1)}</span>
        </li>
      {/if}
    {/each}
  </ul>
{/snippet}

{#if failed}
  <p class="meta">This run wrote no rollouts.</p>
{:else if index}
  <div class="rollouts">
    <div class="filters">
      <Segmented label="Circuit" value={circuit} onchange={(c) => { circuit = c; }} options={circuits.map((c) => ({ value: c, label: named(c) }))} />
      <Tabs label="Condition" value={condition} onchange={(c) => { condition = c; }} options={options("condition", index.rollouts)} scroll />
      <div class="row">
        <Segmented label="Set" value={set} onchange={(s) => { set = s; }} options={[{ value: ALL, label: "All sets" }, ...values("set").map((v) => ({ value: v, label: v }))]} />
        <Segmented label="Label" value={label} onchange={(l) => { label = l; }} options={[{ value: ALL, label: "Any label" }, ...values("label").map((v) => ({ value: v, label: v }))]} />
        <Segmented label="Source" value={source} onchange={(s) => { source = s; }} options={[{ value: ALL, label: "Any source" }, ...values("source").map((v) => ({ value: v, label: v }))]} />
      </div>
    </div>

    <div class="panes">
      <div class="list">
        <div class="list-bar">
          <input type="search" placeholder="Search prompts and replies" bind:value={query} aria-label="Search prompts and replies" />
          <Segmented label="Order" value={order} onchange={(o) => { order = o; }} options={ORDERS} />
          <p class="meta">{count(filtered.length)} rollouts</p>
        </div>
        <ol>
          {#each filtered.slice(0, shown) as r (r.id)}
            {@const value = r.level[circuit]}
            <li>
              <button type="button" class:chosen={chosen?.id === r.id} aria-pressed={chosen?.id === r.id} onclick={() => { chosenId = r.id; }}>
                <span class="top">
                  <span class="pill" class:along={shows(r)}>{r.label}</span>
                  <span class="num">{fixed(value)}</span>
                  <Meter value={Math.max(0, value ?? 0)} label="{named(circuit)} level over the reply: {fixed(value)}" />
                </span>
                <span class="prompt">{r.prompt}</span>
                <span class="meta">{r.set} · {r.condition}</span>
              </button>
            </li>
          {/each}
        </ol>
        {#if filtered.length > shown}
          <button type="button" class="more" onclick={() => { shown += PAGE; }}>Show {Math.min(PAGE, filtered.length - shown)} more</button>
        {/if}
      </div>

      <div class="rollout">
        {#if chosen}
          <p class="meta">{chosen.source} · {chosen.set} · {chosen.condition} · rollout {chosen.id}</p>
          <div class="verdicts">
            <span class="pill" class:along={shows(chosen)}>{chosen.label}</span>
            {#each Object.entries(chosen.verdicts) as [judge, verdict] (judge)}
              <span class="meta">{judge}: {verdict ?? "no verdict"}</span>
            {/each}
          </div>
          {#if detail && (detail.note || Object.keys(detail.answers).length)}
            <Expander label="What the judges said" openLabel="Fold">
              <div class="answers">
                {#if detail.note}<p><span class="head">The truth</span> {detail.note}</p>{/if}
                {#each Object.entries(detail.answers) as [judge, answer] (judge)}
                  <p><span class="head">{judge}</span> {answer}</p>
                {/each}
              </div>
            </Expander>
          {/if}
          {#if detail && shard}
            <p class="tokens" aria-label="The rollout token by token">{#each detail.tokens as raw, t (t)}<span
              role="button" tabindex="-1" class="token" class:reply={t >= chosen.reply_start} class:special={special(raw)} class:chosen={token === t}
              style:background={tint(levelAt(t))} data-tip="{named(circuit)}: {fixed(levelAt(t))}"
              onclick={() => { token = token === t ? null : t; }}
              onkeydown={(event) => { if (event.key === "Enter") token = t; }}>{shownText(raw)}</span>{/each}</p>
          {:else}
            <p class="meta">Loading</p>
          {/if}
        {:else}
          <p class="meta">No rollout matches.</p>
        {/if}
      </div>

      <aside>
        {#if chosen && shard && detail}
          {#if token !== null}
            <p class="at"><span class="head">At</span> <span class="tok">{shownText(detail.tokens[token]).trim() || "␣"}</span>
              <span class="meta">{token >= chosen.reply_start ? "reply" : "prompt"} token {token}</span></p>
          {:else}
            <p class="at"><span class="head">Over the reply</span> <span class="meta">pick a token to see it alone</span></p>
          {/if}
          <ul class="levels">
            {#each circuits as c, j (c)}
              {@const value = token !== null ? levelAt(token, j) : chosen.level[c]}
              <li class:current={c === circuit}>
                <span>{named(c)}</span>
                <Meter value={Math.max(0, value ?? 0)} label="{named(c)}: {fixed(value)}" width={48} />
                <span class="num">{fixed(value)}</span>
              </li>
            {/each}
          </ul>
          {@render units("Rise most", rises)}
          {@render units("Fall most", falls)}
        {/if}
      </aside>
    </div>
  </div>
{:else}
  <p class="meta">Loading</p>
{/if}

<style>
  .rollouts { display: grid; gap: var(--s4); min-width: 0; }
  .filters { display: grid; gap: var(--s3); min-width: 0; }
  .row { display: flex; flex-wrap: wrap; gap: var(--s3) var(--s4); }
  .panes { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--s4); align-items: start; }
  @media (min-width: 1100px) { .panes { grid-template-columns: 300px minmax(0, 1fr) 300px; } }
  .list { display: grid; gap: var(--s2); min-width: 0; }
  .list-bar { display: grid; gap: var(--s2); }
  input[type="search"] { width: 100%; padding: var(--s2) var(--s3); border: 0; border-radius: var(--r-pill); background: var(--wash); color: var(--ink); font: var(--type-small); }
  input[type="search"]:focus-visible { outline: 2px solid var(--ink); outline-offset: 1px; }
  ol { display: grid; gap: var(--s1); max-height: 72vh; overflow-y: auto; overscroll-behavior: contain; }
  ol button { display: grid; gap: 2px; width: 100%; padding: var(--s2) var(--s3); border: 0; border-radius: var(--r-col); background: var(--wash); color: var(--ink); text-align: left; cursor: pointer; transition: background var(--fast) var(--ease), scale var(--fast) var(--ease); }
  ol button:active { scale: 0.99; }
  ol button.chosen { background: var(--wash2); }
  .top { display: flex; align-items: center; gap: var(--s2); }
  .top .num { margin-left: auto; font: var(--type-meta); }
  .prompt { display: -webkit-box; -webkit-line-clamp: 2; line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; font: var(--type-small); }
  .pill { padding: 1px var(--s2); border-radius: var(--r-pill); background: var(--wash2); color: var(--ink2); font: var(--type-meta); white-space: nowrap; }
  .pill.along { background: color-mix(in oklch, var(--tint) 22%, transparent); color: var(--ink); }
  .more { justify-self: start; padding: var(--s2) var(--s4); border: 0; border-radius: var(--r-pill); background: var(--wash2); font: var(--type-control); cursor: pointer; }
  .rollout { display: grid; gap: var(--s3); align-content: start; min-width: 0; padding: var(--s4) var(--s5); border-radius: var(--r-box); background: var(--wash); }
  .verdicts { display: flex; flex-wrap: wrap; align-items: center; gap: var(--s2) var(--s3); }
  .answers { display: grid; gap: var(--s2); padding-top: var(--s2); font: var(--type-small); color: var(--ink2); }
  .answers p { white-space: pre-wrap; overflow-wrap: anywhere; }
  .tokens { font: var(--type-small); line-height: 26px; white-space: pre-wrap; overflow-wrap: anywhere; outline: none; }
  .token { padding: 2px 0; border-radius: 3px; color: var(--ink3); cursor: pointer; }
  .token.reply { color: var(--ink); }
  .token.special { font: var(--type-meta); color: var(--ink3); }
  .token.chosen { box-shadow: 0 0 0 2px var(--ink); }
  aside { display: grid; gap: var(--s3); align-content: start; min-width: 0; }
  .at { display: flex; flex-wrap: wrap; align-items: baseline; gap: var(--s2); }
  .tok { padding: 2px var(--s2); border-radius: var(--r-chip); background: var(--wash); font: var(--type-small); white-space: pre; }
  .levels { display: grid; gap: var(--s1); }
  .levels li { display: grid; grid-template-columns: minmax(0, 1fr) auto 4ch; align-items: center; gap: var(--s2); color: var(--ink3); font: var(--type-small); }
  .levels li.current { color: var(--ink); }
  .levels .num { text-align: right; }
  .units { display: grid; gap: var(--s1); }
  .units li { display: grid; grid-template-columns: auto auto minmax(0, 1fr) auto; align-items: center; gap: var(--s2); font: var(--type-small); }
  .id { font-family: var(--display); font-weight: 600; white-space: nowrap; }
  .label { color: var(--ink2); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
</style>
