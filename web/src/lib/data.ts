// What the experiments write under /circuits (neural_circuits/export.py and scripts/views.py), as the page reads it.
// These types mirror that output: change both together.

export type Kind = "attn" | "mlp";
export interface Label { fires: string; fires_conf: number; writes: string; writes_conf: number }
export type Labels = { plus: Label | null; minus: Label | null };

export interface Site { layer: number; kind: Kind; width: number; start: number }

// An experiment's view.json: what its run showed, as sections of a few kinds.

export interface Run { date: string; commit: string; gpu: string; batch_size: number; container_seconds: number; estimated_usd: number }

/** What every section has: its title, the one sentence of what to see in it, and for a table or bars how to read
 * them. The other kinds read the same way every time, so the page says how (ExperimentPage's READ). */
interface Said { title: string; takeaway: string; read?: string }

export type Control = "none" | "circuit" | "random" | "dense";

/** A row of the control curve: for each try, its rate, and its fluency and unclear share under `<try>_fluency`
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

export interface RolloutsSection extends Said {
  kind: "rollouts";
  read: string;
  /** What the page calls each circuit the rollouts were read with, by its key in the index. */
  circuits: Record<string, string>;
}

export type Section = ControlSection | TableSection | BarsSection | RolloutsSection;

// The rollouts of a run token by token, as neural_circuits/record.py writes them under <experiment>/rollouts.

/** A unit by its place in the model's flat order, with how far it moved: in deviations from its reference mean. */
export type Moved = [unit: number, z: number];

export interface RolloutRow {
  id: number;
  source: string;
  set: string;
  condition: string;
  prompt: string;
  reply: string;
  label: string;
  /** Whether the judges agree the reply shows the behaviour; null when they do not agree. */
  shows?: boolean | null;
  verdicts: Record<string, string | null>;
  shard: number;
  start: number;
  length: number;
  reply_start: number;
  /** Each circuit's mean level over the reply, by its key. */
  level: Record<string, number | null>;
  up: Moved[];
  down: Moved[];
}

export interface RolloutIndex { circuits: string[]; top: number; shard: number; layers: number; sites: Site[]; rollouts: RolloutRow[] }

export interface RolloutDetail { tokens: string[]; answers: Record<string, string>; note: string | null }

/** A shard's rollouts with their numbers token by token, over the shard's tokens in order. */
export interface Shard {
  rollouts: RolloutDetail[];
  top: number;
  circuits: number;
  upUnits: Int32Array;
  downUnits: Int32Array;
  levels: Float32Array;
  up: Float32Array;
  down: Float32Array;
}

function halves(buffer: ArrayBuffer, offset: number, length: number): Float32Array {
  const raw = new Uint16Array(buffer, offset, length);
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    const h = raw[i], sign = h & 0x8000 ? -1 : 1, exponent = (h >> 10) & 0x1f, fraction = h & 0x3ff;
    out[i] = exponent === 0 ? sign * 2 ** -14 * (fraction / 1024)
      : exponent === 31 ? (fraction ? NaN : sign * Infinity) : sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
  }
  return out;
}

export async function loadRollouts(name: string): Promise<RolloutIndex> {
  return (await get(`${name}/rollouts/index.json`)).json();
}

/** A shard: its JSON and its blocks, rising units, falling units, levels, rises and falls, one after the other. */
export async function loadShard(name: string, shard: number, top: number, circuits: number): Promise<Shard> {
  const stem = `${name}/rollouts/shard-${String(shard).padStart(3, "0")}`;
  const [json, buffer] = await Promise.all([get(`${stem}.json`).then((r) => r.json()), get(`${stem}.bin`).then((r) => r.arrayBuffer())]);
  const n = json.tokens as number;
  const units = n * top, levels = n * circuits;
  return {
    rollouts: json.rollouts,
    top,
    circuits,
    upUnits: new Int32Array(buffer, 0, units),
    downUnits: new Int32Array(buffer, units * 4, units),
    levels: halves(buffer, units * 8, levels),
    up: halves(buffer, units * 8 + levels * 2, units),
    down: halves(buffer, units * 8 + levels * 2 + units * 2, units),
  };
}

/** Neuron Lens's labels of a layer's units named in the rollouts, by unit; none for a model it has not labelled. */
export async function loadLabels(name: string, layer: number): Promise<Record<string, Labels>> {
  const response = await fetch(`/circuits/${name}/rollouts/labels/L${String(layer).padStart(2, "0")}.json`);
  return response.ok && response.headers.get("content-type")?.includes("json") ? response.json() : {};
}

/** The unit at a place in the model's flat order. */
export function unitAt(sites: Site[], unit: number): { layer: number; kind: Kind; neuron: number } {
  let lo = 0, hi = sites.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (sites[mid].start <= unit) lo = mid; else hi = mid - 1;
  }
  return { layer: sites[lo].layer, kind: sites[lo].kind, neuron: unit - sites[lo].start };
}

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

export const percent = (share: number) => `${Math.round(share * 100)}%`;
export const fixed = (value: number | null | undefined, digits = 2) =>
  value === null || value === undefined || Number.isNaN(value) ? "–" : value.toFixed(digits).replace("-", "−");
/** A ranking's name as it reads: "instructed.reply.grad" becomes "instructed · reply · grad". */
export const spaced = (name: string) => name.replaceAll(".", " · ");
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
