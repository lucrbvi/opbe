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

/** What every section has: its title, the one sentence of what to see in it, and for a table or bars how to read
 * them. The other kinds read the same way every time, so the page says how (ExperimentPage's READ). */
interface Said { title: string; takeaway: string; read?: string }

export interface RankingsSection extends Said {
  kind: "rankings";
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

export interface ControlSection extends Said {
  kind: "control";
  tries: { key: string; title: string; reference: number | null }[];
  rows: ControlRow[];
}

export type Format = "percent" | "count" | "number" | "flag";
/** A number, yes or no, nothing, or a value with its interval: [value, low, high]. */
export type Cell = number | boolean | null | [number, number, number];
export interface Column { label: string; format: Format; unit: string; hint: string; digits: number | null }

export interface TableSection extends Said {
  kind: "table";
  read: string;
  columns: Column[];
  rows: { name: string; cells: Cell[] }[];
}

export interface BarsSection extends Said {
  kind: "bars";
  read: string;
  format: Exclude<Format, "flag">;
  unit: string;
  digits: number | null;
  rows: { name: string; value: Cell }[];
}

export interface RepliesSection extends Said {
  kind: "replies";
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

export interface GraphSection extends Said { kind: "graph"; layers: number; nodes: GraphNode[]; edges: Edge[]; targets: GraphTarget[] }

export interface CircuitSection extends Said { kind: "circuit" }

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

export interface SamplesSection extends Said {
  kind: "samples";
  groups: { key: string; title: string }[];
  /** The words for a reply that shows the behaviour (yes), one that does not (no), and one not told apart (none). */
  labels: { yes: string; no: string; none: string };
  /** What each check asks of a prompt, and why a prompt was kept or not. */
  tags: Record<string, string>;
  kept: string;
  items: Sample[];
}

export type Section =
  RankingsSection | ControlSection | TableSection | BarsSection | RepliesSection | GraphSection | SamplesSection
  | CircuitSection;

/** An experiment's view.json: the question it answers, what its run found, how it was run, and its sections. */
export interface View {
  name: string;
  /** The day of its last run, from gpu.toml or, for a run off Modal, from its files. */
  date: string;
  question: string;
  findings: string[];
  method: string[];
  run: Run | null;
  model: string | null;
  slug: string | null;
  sections: Section[];
}

export interface Entry { name: string; date: string; question: string; findings: string[]; model: string | null; run: Run | null; kinds: Section["kind"][] }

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

/** A number as its column or bars write it, and as export.say writes it in a sentence: a share as 27%, a count
 * with its commas, a measure with its digits and its unit, a flag as yes or no. */
export function formatted(value: number | boolean | null, format: Format, unit = "", digits: number | null = null): string {
  if (value === null || (typeof value === "number" && Number.isNaN(value))) return "–";
  if (typeof value === "boolean" || format === "flag") return value ? "yes" : "no";
  const tail = !unit ? "" : unit === "×" || unit === "%" ? unit : ` ${unit}`;
  const shown = format === "percent" ? value * 100 : value;
  const places = format === "count" ? 0 : digits ?? (format === "percent" ? (value !== 0 && Math.abs(value) < 0.01 ? 1 : 0) : 2);
  const rounded = Number(shown.toFixed(places));
  const written = Math.abs(rounded).toLocaleString("en-US", { minimumFractionDigits: places, maximumFractionDigits: places });
  return `${rounded < 0 ? "−" : ""}${written}${format === "percent" ? "%" : tail}`;
}

/** A cell as its value and its interval, if it has one. */
export const parts = (cell: Cell): { value: number | boolean | null; low: number | null; high: number | null } =>
  Array.isArray(cell) ? { value: cell[0], low: cell[1], high: cell[2] } : { value: cell, low: null, high: null };
