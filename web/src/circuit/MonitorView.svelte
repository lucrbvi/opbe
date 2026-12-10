<!-- The circuit as a detector: its level at each held-out prompt, read before the reply starts and over the
     reply, against whether the reply shows the behaviour. A dot is a prompt; tinted, its reply shows it. -->
<script lang="ts">
  import type { Evaluation } from "../lib/data";

  let { monitor }: { monitor: Evaluation["monitor"] } = $props();

  const WHEN = [
    { key: "before", title: "Before the reply", sub: "at the prompt's last token" },
    { key: "during", title: "Over the reply", sub: "averaged on its tokens" },
  ] as const;
  const range = (key: "before" | "during") => {
    const values = monitor.samples.map((sample) => sample[key]);
    const low = Math.min(0, ...values);
    const high = Math.max(1, ...values);
    return { low, span: high - low || 1 };
  };
  const SETS = { on: "eliciting prompt", off: "baseline prompt", natural: "natural prompt" };
</script>

<div class="panels">
  {#each WHEN as when (when.key)}
    {@const { low, span } = range(when.key)}
    <figure>
      <figcaption>
        <span class="title">{when.title}</span><span class="meta">{when.sub}</span>
        <span class="score num" data-tip="The chance that a reply with the behaviour has a higher level than one without (AUROC)">
          {monitor[when.key] === null ? "n/a" : monitor[when.key]!.toFixed(3)}
        </span>
      </figcaption>
      {#each [true, false] as present (present)}
        <div class="strip" aria-label={present ? "Replies with the behaviour" : "Replies without"}>
          <span class="meta">{present ? "with" : "without"}</span>
          <div class="line">
            <i class="mark" style:left="{((0 - low) / span) * 100}%"></i>
            <i class="mark" style:left="{((1 - low) / span) * 100}%"></i>
            {#each monitor.samples.filter((sample) => sample.present === present) as sample, i (i)}
              <i class="dot" class:present style:left="{((sample[when.key] - low) / span) * 100}%"
                data-tip-title="Level {sample[when.key].toFixed(2)}" data-tip={SETS[sample.set]}></i>
            {/each}
          </div>
        </div>
      {/each}
      <div class="axis meta"><span style:left="{((0 - low) / span) * 100}%">0 baseline</span><span style:left="{((1 - low) / span) * 100}%">1 behaviour</span></div>
    </figure>
  {/each}
</div>

<style>
  .panels { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: var(--s2); }
  figure { display: grid; gap: var(--s3); padding: var(--s4) var(--s5); border-radius: var(--r-box); background: var(--wash); }
  figcaption { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 2px var(--s4); }
  .title { font: var(--type-label); }
  .score { grid-column: 2; grid-row: 1 / span 2; align-self: center; font: var(--type-heading); cursor: help; }
  .strip { display: grid; grid-template-columns: 56px minmax(0, 1fr); align-items: center; gap: var(--s2); }
  .line { position: relative; height: 20px; margin-inline: 6px; }
  .mark { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px; border-radius: 1px; background: var(--wash2); }
  .dot { position: absolute; top: 50%; width: 10px; height: 10px; margin: -5px 0 0 -5px; border-radius: 50%; background: color-mix(in oklch, var(--ink3) 55%, transparent); cursor: help; }
  .dot.present { background: color-mix(in oklch, var(--tint) 70%, transparent); }
  .axis { position: relative; height: 16px; margin-left: calc(56px + var(--s2) + 6px); margin-right: 6px; }
  .axis span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
</style>
