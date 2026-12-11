// What the experiments write under /circuits (neural_circuits/export.py and scripts/views.py), as the page reads it.
// These types mirror that output: change both together.

export type Kind = "attn" | "mlp";
export type SetName = "on" | "off" | "natural";

export interface Label { fires: string; fires_conf: number; writes: string; writes_conf: number }
export type Labels = { plus: Label | null; minus: Label | null };

export interface Unit {
  rank: number;
  layer: number;
  kind: Kind;
  neuron: number;
  on: number;
  off: number;
  std: number;
  write: number;
  score: number;
  labels: Labels | null;
}

export interface Site { layer: number; kind: Kind; width: number; start: number }

export interface Behavior { name: string; title: string; on: string | null; off: string | null }

export interface Circuit {
  name: string;
  model: string;
  slug: string;
  behavior: Behavior;
  k: number;
  pairs: number;
  commit: string | null;
  created: string;
  experiment: { find: number; held: number; max_new_tokens: number; ks: number[] };
  layers: number;
  sites: Site[];
  units: Unit[];
}

export interface CurveRow { k: number; units: "none" | "circuit" | "random"; on: number; off: number; natural_off: number }

export interface Evaluation {
  prompts: Record<SetName, string[]>;
  curve: CurveRow[];
  replies: Record<string, Record<string, string[]>>;
  monitor: {
    k: number;
    before: number | null;
    during: number | null;
    samples: { set: SetName; present: boolean; before: number; during: number }[];
  };
}

export interface Variant {
  steer: number;
  reply: string;
  present: boolean;
  tokens: string[];
  reply_start: number;
  level: number[];
  by_layer: number[][];
  watched: number[][];
}

export interface Trace { set: SetName; prompt: string; variants: Variant[] }

export interface Traces { k: number; watched: number[]; traces: Trace[] }

// An experiment's view.json: what its run showed, as sections of a few kinds.

export interface Run { date: string; commit: string; gpu: string; batch_size: number; container_seconds: number; estimated_usd: number }

export interface ViewUnit { unit: number; layer: number; kind: Kind; neuron: number; on: number; off: number; labels: Labels | null }

export interface Ranking { name: string; top: number[]; units: ViewUnit[] }

export interface RankingsSection {
  kind: "rankings";
  title: string;
  k: number;
  layers: number;
  sites: Site[];
  rankings: Ranking[];
  overlap: Record<string, Record<string, number>>;
}

export type Control = "none" | "circuit" | "random" | "dense";

/** A row of evaluate.compare: for each try, its rate, and its fluency and unclear share under `<try>_fluency`
 * and `<try>_unclear`. */
export interface ControlRow { ranking: string | null; k: number; units: Control; [column: string]: number | string | null }

export interface ControlSection {
  kind: "control";
  title: string;
  tries: { key: string; title: string; reference: number | null }[];
  rows: ControlRow[];
}

export interface TableSection {
  kind: "table";
  title: string;
  columns: string[];
  shade: boolean;
  rows: { name: string; cells: (number | null)[] }[];
}

export interface RepliesSection {
  kind: "replies";
  title: string;
  tries: { key: string; title: string; prompts: string[]; plain: string[] }[];
  /** By "<ranking>.<k>", then by try. */
  pushed: Record<string, Record<string, string[]>>;
}

export interface GraphNode {
  unit: number;
  layer: number;
  kind: Kind;
  neuron: number;
  delta: number;
  in_reply_grad: boolean;
  in_decision_grad: boolean;
  labels: Labels | null;
}

export interface Check { predicted: number; measured: number }

export interface GraphTarget {
  target: number;
  level: number;
  delta: number;
  edges_sum: number;
  sources_for_half: number;
  sources_for_most: number;
  mean_source_layer: number;
  in_reply_grad: number;
  in_decision_grad: number;
  pushed_10?: Check;
  pushed_100?: Check;
}

export interface Edge { source: number; target: number; edge: number }

export interface GraphSection { kind: "graph"; title: string; layers: number; nodes: GraphNode[]; edges: Edge[]; targets: GraphTarget[] }

export interface CircuitSection { kind: "circuit"; title: string }

export interface Sample {
  group: string;
  prompt: string;
  note: string | null;
  kept: boolean;
  /** What the judges said of the prompt itself, by check: true, false, or null when they split. */
  tags: Record<string, boolean | null>;
  yes: number;
  no: number;
  unclear: number;
  replies: { text: string; label: boolean | null; extra: string | null }[];
}

export interface SamplesSection {
  kind: "samples";
  title: string;
  groups: { key: string; title: string }[];
  /** The words for a reply that shows the behaviour (yes), one that does not (no), and one not told apart (none). */
  labels: { yes: string; no: string; none: string };
  /** What each check asks of a prompt, and why a prompt was kept or not. */
  tags: Record<string, string>;
  kept: string;
  items: Sample[];
}

export type Section =
  RankingsSection | ControlSection | TableSection | RepliesSection | GraphSection | SamplesSection | CircuitSection;

export interface View {
  name: string;
  title: string;
  about: string[];
  run: Run | null;
  model: string | null;
  slug: string | null;
  sections: Section[];
}

export interface Entry { name: string; title: string; model: string | null; run: Run | null; kinds: Section["kind"][] }

export interface Loaded {
  circuit: Circuit;
  evaluation: Evaluation;
  traces: Traces;
  /** Per unit in the model's flat order: its rank from 1, negative where the behaviour lowers the unit. */
  ranks: Int32Array;
}

async function get(path: string): Promise<Response> {
  const response = await fetch(`/circuits/${path}`);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response;
}

/** The experiments run so far, newest first; none when no experiment has run. */
export async function loadIndex(): Promise<Entry[]> {
  const response = await fetch("/circuits/index.json");
  return response.ok && response.headers.get("content-type")?.includes("json") ? response.json() : [];
}

export async function loadView(name: string): Promise<View> {
  return (await get(`${name}/view.json`)).json();
}

export async function loadCircuit(name: string): Promise<Loaded> {
  const [circuit, evaluation, traces, ranks] = await Promise.all([
    get(`${name}/circuit.json`).then((r) => r.json()),
    get(`${name}/eval.json`).then((r) => r.json()),
    get(`${name}/traces.json`).then((r) => r.json()),
    get(`${name}/ranks.bin`).then((r) => r.arrayBuffer()),
  ]);
  return { circuit, evaluation, traces, ranks: new Int32Array(ranks) };
}

/** A layer's place on the depth ramp, violet at layer 0 and cyan at the last: Ledger's one accent. */
export function depthColor(layer: number, layers: number): string {
  const share = layers > 1 ? Math.round(100 - (layer / (layers - 1)) * 100) : 100;
  return `color-mix(in oklch, var(--deep) ${share}%, var(--late))`;
}

export const unitId = (unit: { layer: number; kind: Kind; neuron: number }) =>
  `L${unit.layer}·${unit.kind === "mlp" ? "n" : "a"}${unit.neuron}`;

/** The unit's page on Neuron Lens. */
export const unitHref = (slug: string, unit: { layer: number; kind: Kind; neuron: number }) =>
  `https://neuron-lens.com/${slug}/L${unit.layer}/${unit.kind === "mlp" ? "n" : "a"}${unit.neuron}`;

/** The pole the behaviour acts on: the side the unit sits on where it is loudest, and whether the behaviour
 * makes it louder there or quieter. */
export function pole(unit: { on: number; off: number }): { side: "plus" | "minus"; louder: boolean } {
  const louder = Math.abs(unit.on) >= Math.abs(unit.off);
  return { side: (louder ? unit.on : unit.off) >= 0 ? "plus" : "minus", louder };
}

export const percent = (share: number) => `${Math.round(share * 100)}%`;
export const fixed = (value: number | null | undefined, digits = 2) =>
  value === null || value === undefined || Number.isNaN(value) ? "–" : value.toFixed(digits).replace("-", "−");
/** A ranking's name as it reads: "instructed.reply.grad" becomes "instructed · reply · grad". */
export const spaced = (name: string) => name.replaceAll(".", " · ");
/** A name split at its last dot: a ranking into its circuit and its score, a pushed key into its ranking and k. */
export function split(name: string): [string, string] {
  const at = name.lastIndexOf(".");
  return at < 0 ? [name, ""] : [name.slice(0, at), name.slice(at + 1)];
}
export const count = (n: number) => n.toLocaleString("en-US");
