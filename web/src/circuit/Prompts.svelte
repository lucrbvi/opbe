<!-- A few held-out prompts token by token, as the model answers them and with the circuit pushed. A token's
     tint is the circuit's level there, from none at the baseline's level to full at the behaviour's. Choosing a
     token shows which layers carry its level and where the circuit's first units sit. -->
<script lang="ts">
  import { Tabs } from "@stdlogits/ledger";
  import { depthColor, pole, unitHref, unitId, type Circuit, type SetName, type Traces, type Variant } from "../lib/data";
  import UnitMark from "./UnitMark.svelte";

  let { traces, circuit }: { traces: Traces; circuit: Circuit } = $props();

  const SETS: { value: SetName; label: string; hint: string }[] = [
    { value: "off", label: "Baseline prompt", hint: "The circuit is pushed on" },
    { value: "on", label: "Eliciting prompt", hint: "The circuit is pushed off" },
    { value: "natural", label: "Natural", hint: "No system prompt; the circuit is pushed off" },
  ];
  const STEER: Record<string, string> = { "0": "As it is", "1": "Circuit pushed on", "-1": "Circuit pushed off" };

  let set = $state<SetName>("off");
  let index = $state(0);
  let picked = $state<{ variant: number; token: number } | null>(null);

  const inSet = $derived(traces.traces.filter((trace) => trace.set === set));
  const trace = $derived(inSet[Math.min(index, inSet.length - 1)]);
  const chosen = $derived.by(() => {
    if (!trace) return null;
    const variant = Math.min(picked?.variant ?? trace.variants.length - 1, trace.variants.length - 1);
    const shown = trace.variants[variant];
    return { variant, token: Math.min(picked?.token ?? shown.reply_start, shown.tokens.length - 1), shown };
  });

  const tint = (level: number) => `color-mix(in oklch, var(--tint) ${Math.round(Math.max(0, Math.min(1, level)) * 46)}%, transparent)`;
  const shownText = (token: string) => token.replaceAll("\n", "⏎\n");
  const layerScale = (shown: Variant) => Math.max(1e-6, ...shown.by_layer.flat().map(Math.abs));
  /** The watched units that sit furthest from their baseline at the token: the circuit's first units, in rank order. */
  const moved = (shown: Variant, token: number) =>
    shown.watched[token].map((value, i) => ({ value, unit: circuit.units[i] })).filter((entry) => entry.unit)
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 8);
</script>

<div class="prompts">
  <Tabs label="Prompts" options={SETS} value={set} onchange={(value) => { set = value; index = 0; picked = null; }} />
  {#if trace && chosen}
    <ul class="list">
      {#each inSet as item, i (item.prompt)}
        <li><button type="button" class:chosen={item === trace} aria-pressed={item === trace} onclick={() => { index = i; picked = null; }}>{item.prompt}</button></li>
      {/each}
    </ul>
    <div class="panes">
      <div class="variants">
        {#each trace.variants as shown, v (v)}
          <section>
            <header>
              <span class="head">{STEER[String(shown.steer)]}</span>
              <span class="pill" class:present={shown.present}>{shown.present ? "shows the behaviour" : "does not show it"}</span>
            </header>
            <p class="tokens">{#each shown.tokens as token, t (t)}<span role="button" tabindex="0" class="token" class:reply={t >= shown.reply_start}
              class:chosen={chosen.variant === v && chosen.token === t} style:background={tint(shown.level[t])}
              onclick={() => { picked = { variant: v, token: t }; }}
              onkeydown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); picked = { variant: v, token: t }; } }}>{shownText(token)}</span>{/each}</p>
          </section>
        {/each}
      </div>
      <aside>
        <p class="at"><span class="head">Level at</span> <span class="tok">{shownText(chosen.shown.tokens[chosen.token]).trim() || "␣"}</span> <span class="num level">{chosen.shown.level[chosen.token].toFixed(2)}</span></p>
        <div class="layers" aria-label="The level by layer" style:--count={circuit.layers}>
          {#each chosen.shown.by_layer[chosen.token] as value, l (l)}
            <span data-tip-title="L{l}" data-tip={value.toFixed(3)}>
              <i class:down={value < 0} style:height="{(Math.abs(value) / layerScale(chosen.shown)) * 50}%" style:background={depthColor(l, circuit.layers)}></i>
            </span>
          {/each}
        </div>
        <p class="head">The first units there</p>
        <ul class="units">
          {#each moved(chosen.shown, chosen.token) as { value, unit } (unit.rank)}
            {@const side = pole(unit).side}
            <li>
              <UnitMark kind={unit.kind} color={depthColor(unit.layer, circuit.layers)} />
              <a class="id" href={unitHref(circuit.slug, unit)} target="_blank" rel="noreferrer">{unitId(unit)}</a>
              <span class="label">{unit.labels?.[side]?.fires ?? ""}</span>
              <span class="num meta" data-tip="0 at the unit's baseline mean, 1 at its mean under the behaviour">{value.toFixed(2)}</span>
            </li>
          {/each}
        </ul>
      </aside>
    </div>
  {:else}
    <p class="meta">No prompt was traced in this set.</p>
  {/if}
</div>

<style>
  .prompts { display: grid; gap: var(--s4); min-width: 0; }
  .list { display: flex; flex-wrap: wrap; gap: var(--s1); }
  .list button { padding: var(--s1) var(--s3); border: 0; border-radius: var(--r-pill); background: var(--wash); color: var(--ink2); font: var(--type-small); cursor: pointer; transition: background var(--fast) var(--ease), color var(--fast) var(--ease); }
  .list button.chosen { background: var(--ink); color: var(--paper); }
  .panes { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--s5); container-type: inline-size; }
  @media (min-width: 960px) { .panes { grid-template-columns: minmax(0, 1fr) 340px; } }
  .variants { display: grid; gap: var(--s2); align-content: start; }
  section { display: grid; gap: var(--s3); padding: var(--s4) var(--s5); border-radius: var(--r-box); background: var(--wash); }
  section header { display: flex; align-items: center; justify-content: space-between; gap: var(--s3); }
  .pill { padding: 2px var(--s2); border-radius: var(--r-pill); background: var(--wash2); color: var(--ink2); font: var(--type-meta); }
  .pill.present { background: color-mix(in oklch, var(--tint) 22%, transparent); color: var(--ink); }
  .tokens { font: var(--type-small); line-height: 26px; white-space: pre-wrap; overflow-wrap: anywhere; }
  .token { padding: 2px 0; border-radius: 3px; color: var(--ink3); cursor: pointer; }
  .token.reply { color: var(--ink); }
  .token.chosen { box-shadow: 0 0 0 2px var(--ink); }
  aside { display: grid; gap: var(--s3); align-content: start; }
  .at { display: flex; align-items: baseline; gap: var(--s2); }
  .tok { padding: 2px var(--s2); border-radius: var(--r-chip); background: var(--wash); font: var(--type-small); }
  .level { margin-left: auto; font: var(--type-lead); }
  .layers { display: grid; grid-template-columns: repeat(var(--count), minmax(0, 1fr)); gap: 1px; height: 96px; padding: var(--s2); border-radius: var(--r-box); background: var(--wash); }
  .layers span { position: relative; }
  .layers i { position: absolute; left: 12%; right: 12%; bottom: 50%; min-height: 1px; border-radius: 2px; transition: height var(--glide) var(--ease); }
  .layers i.down { bottom: auto; top: 50%; opacity: 0.45; }
  .units { display: grid; gap: var(--s1); }
  .units li { display: grid; grid-template-columns: auto auto minmax(0, 1fr) auto; align-items: center; gap: var(--s2); font: var(--type-small); }
  .id { font-family: var(--display); font-weight: 600; }
  .label { color: var(--ink2); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
</style>
