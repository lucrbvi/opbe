// What the experiments write under /circuits (neural_circuits/export.py), as the page reads it.
// These types mirror that module's output: change both together.

export type Kind = "attn" | "mlp";
export type SetName = "on" | "off" | "natural";

export interface Label { fires: string; fires_conf: number; writes: string; writes_conf: number }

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
  labels: { plus: Label | null; minus: Label | null } | null;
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

export interface Entry {
  name: string;
  model: string;
  slug: string;
  behavior: Behavior;
  k: number;
  units: number;
  created: string;
  at_k: CurveRow | null;
}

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

/** The circuits found so far; none when no experiment has run. */
export async function loadIndex(): Promise<Entry[]> {
  const response = await fetch("/circuits/index.json");
  return response.ok && response.headers.get("content-type")?.includes("json") ? response.json() : [];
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
export function pole(unit: Unit): { side: "plus" | "minus"; louder: boolean } {
  const louder = Math.abs(unit.on) >= Math.abs(unit.off);
  return { side: (louder ? unit.on : unit.off) >= 0 ? "plus" : "minus", louder };
}

export const percent = (share: number) => `${Math.round(share * 100)}%`;
export const count = (n: number) => n.toLocaleString("en-US");
