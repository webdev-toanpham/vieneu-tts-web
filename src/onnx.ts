// The backbone as one ONNX model. VieNeu ships it as two graphs, prefill (the whole prompt
// at once) and decode (one step with the KV cache), reading the same external weights;
// ONNX Runtime would load those weights once per session, 104 MB each. This joins them
// into one model whose If node runs the prefill graph when the cache is empty and the
// decode graph otherwise, both reading one copy of the weights: same nodes, same outputs.
//
// Done on the model bytes with a minimal protocol-buffer reader and writer, so the files
// stay the ones downloaded from Hugging Face (and kept in the cache).

// ── Protocol buffers ──────────────────────────────────────────────────────────────────

interface Field {
  no: number;
  wire: number;
  /** The whole field, key included: copied as is. */
  raw: Uint8Array;
  /** Length-delimited fields: the payload. */
  bytes: Uint8Array;
  /** Varint fields: the value. */
  value: number;
}

function readVarint(buf: Uint8Array, at: number): [number, number] {
  let value = 0;
  for (let scale = 1; ; scale *= 128) {
    if (at >= buf.length) throw new Error('onnx: truncated varint');
    const b = buf[at++];
    value += (b & 0x7f) * scale;
    if (b < 0x80) return [value, at];
  }
}

function fields(buf: Uint8Array): Field[] {
  const out: Field[] = [];
  for (let at = 0; at < buf.length; ) {
    const start = at;
    const [key, next] = readVarint(buf, at);
    at = next;
    const no = Math.floor(key / 8);
    const wire = key % 8;
    let bytes = buf.subarray(0, 0);
    let value = 0;
    if (wire === 0) [value, at] = readVarint(buf, at);
    else if (wire === 1) at += 8;
    else if (wire === 5) at += 4;
    else if (wire === 2) {
      const [len, from] = readVarint(buf, at);
      bytes = buf.subarray(from, from + len);
      at = from + len;
    } else throw new Error(`onnx: unsupported wire type ${wire}`);
    if (at > buf.length) throw new Error('onnx: truncated field');
    out.push({ no, wire, raw: buf.subarray(start, at), bytes, value });
  }
  return out;
}

const utf8 = new TextEncoder();
const fromUtf8 = new TextDecoder();

function varint(n: number): number[] {
  const out: number[] = [];
  while (n >= 0x80) {
    out.push((n % 128) | 0x80);
    n = Math.floor(n / 128);
  }
  out.push(n);
  return out;
}

function concat(parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

/** A length-delimited field: a message, string or bytes. */
const ld = (no: number, payload: Uint8Array | string): Uint8Array => {
  const bytes = typeof payload === 'string' ? utf8.encode(payload) : payload;
  return concat([Uint8Array.from([...varint(no * 8 + 2), ...varint(bytes.length)]), bytes]);
};
const vi = (no: number, n: number): Uint8Array => Uint8Array.from([...varint(no * 8), ...varint(n)]);
const message = (...parts: Uint8Array[]) => concat(parts);

const text = (f: Field) => fromUtf8.decode(f.bytes);
const first = (fs: Field[], no: number) => fs.find((f) => f.no === no);

// ── ONNX messages (onnx.proto field numbers) ─────────────────────────────────────────

const MODEL = { graph: 7 };
const GRAPH = { node: 1, name: 2, initializer: 5, input: 11, output: 12 };
const NODE = { input: 1, output: 2, name: 3, opType: 4, attribute: 5 };
const ATTR = { name: 1, i: 3, g: 6, type: 20, INT: 2, GRAPH: 5 };
const TENSOR = { dims: 1, dataType: 2, name: 8, rawData: 9, externalData: 13, dataLocation: 14, INT64: 7, EXTERNAL: 1 };
const VALUE_INFO = { name: 1, type: 2 };

/** "location:offset:length" of an initializer stored in an external file, else null. */
function externalKey(tensor: Field[]): string | null {
  if (first(tensor, TENSOR.dataLocation)?.value !== TENSOR.EXTERNAL) return null;
  const entries = Object.fromEntries(
    tensor
      .filter((f) => f.no === TENSOR.externalData)
      .map((f) => fields(f.bytes))
      .map((kv) => [text(first(kv, 1)!), text(first(kv, 2)!)]),
  );
  return `${entries.location}:${entries.offset ?? 0}:${entries.length ?? ''}`;
}

const nameOf = (msg: Field[], no: number) => {
  const f = first(msg, no);
  return f ? text(f) : '';
};

/** Every value a graph defines: node outputs and initializers. */
function definedNames(graph: Field[]): Set<string> {
  const names = new Set<string>();
  for (const f of graph) {
    if (f.no === GRAPH.node) for (const o of fields(f.bytes).filter((x) => x.no === NODE.output)) names.add(text(o));
    if (f.no === GRAPH.initializer) names.add(nameOf(fields(f.bytes), TENSOR.name));
  }
  return names;
}

/**
 * A graph as an If branch: no inputs (it reads the outer graph's), and without its external
 * initializers (moved to the outer graph); node inputs renamed by `rename`.
 */
function branch(graph: Field[], rename: Map<string, string>): Uint8Array {
  const parts: Uint8Array[] = [];
  for (const f of graph) {
    if (f.no === GRAPH.input) continue;
    if (f.no === GRAPH.initializer && externalKey(fields(f.bytes))) continue;
    if (f.no === GRAPH.node) {
      const node = fields(f.bytes);
      if (node.some((x) => x.no === NODE.attribute && first(fields(x.bytes), ATTR.g)))
        throw new Error('onnx: nested graphs are not supported');
      if (node.some((x) => x.no === NODE.input && rename.has(text(x)))) {
        const renamed = node.map((x) => (x.no === NODE.input && rename.has(text(x)) ? ld(NODE.input, rename.get(text(x))!) : x.raw));
        parts.push(ld(GRAPH.node, concat(renamed)));
        continue;
      }
    }
    parts.push(f.raw);
  }
  return concat(parts);
}

const intAttr = (name: string, i: number) => ld(NODE.attribute, message(ld(ATTR.name, name), vi(ATTR.i, i), vi(ATTR.type, ATTR.INT)));
const graphAttr = (name: string, g: Uint8Array) => ld(NODE.attribute, message(ld(ATTR.name, name), ld(ATTR.g, g), vi(ATTR.type, ATTR.GRAPH)));
const node = (op: string, inputs: string[], outputs: string[], ...attrs: Uint8Array[]) =>
  ld(GRAPH.node, message(...inputs.map((x) => ld(NODE.input, x)), ...outputs.map((x) => ld(NODE.output, x)), ld(NODE.opType, op), ...attrs));
/** A graph output declared like `info` (a ValueInfoProto), under another name. */
const renamedOutput = (info: Field[], name: string) =>
  ld(GRAPH.output, concat(info.map((f) => (f.no === VALUE_INFO.name ? ld(VALUE_INFO.name, name) : f.raw))));

/** Suffix of the merged model's outputs (the branches' outputs keep the plain names). */
export const MERGED_OUTPUT_SUFFIX = '_out';

/**
 * One model from VieNeu's prefill and decode graphs (same external weights). Inputs: the
 * decode graph's (`inputs_embeds` of any length, `position_ids`, `past_k_i`, `past_v_i`);
 * with empty past tensors (length 0) it runs the prefill graph on `inputs_embeds` (and
 * ignores `position_ids`), otherwise the decode step. Outputs: the decode graph's, in the
 * same order, named with MERGED_OUTPUT_SUFFIX.
 */
export function mergeBackbone(prefillModel: Uint8Array, decodeModel: Uint8Array): Uint8Array {
  const prefillTop = fields(prefillModel);
  const prefillGraphField = first(prefillTop, MODEL.graph);
  const decodeGraphField = first(fields(decodeModel), MODEL.graph);
  if (!prefillGraphField || !decodeGraphField) throw new Error('onnx: no graph');
  const prefill = fields(prefillGraphField.bytes);
  const decode = fields(decodeGraphField.bytes);

  // The decode graph's weights, by the prefill graph's names for the same bytes.
  const shared = new Map<string, Field>(); // external key → prefill initializer
  for (const f of prefill.filter((x) => x.no === GRAPH.initializer)) {
    const key = externalKey(fields(f.bytes));
    if (key) shared.set(key, f);
  }
  const rename = new Map<string, string>();
  for (const f of decode.filter((x) => x.no === GRAPH.initializer)) {
    const tensor = fields(f.bytes);
    const key = externalKey(tensor);
    if (!key) continue;
    const same = shared.get(key);
    if (!same) throw new Error(`onnx: decode weight ${nameOf(tensor, TENSOR.name)} is not in the prefill graph`);
    rename.set(nameOf(tensor, TENSOR.name), nameOf(fields(same.bytes), TENSOR.name));
  }

  const inputs = prefill.filter((f) => f.no === GRAPH.input);
  if (inputs.length !== 1) throw new Error('onnx: the prefill graph should have one input');
  const embedsName = nameOf(fields(inputs[0].bytes), VALUE_INFO.name);
  const decodeInputs = decode.filter((f) => f.no === GRAPH.input);
  const decodeInputNames = decodeInputs.map((f) => nameOf(fields(f.bytes), VALUE_INFO.name));
  if (!decodeInputNames.includes(embedsName)) throw new Error(`onnx: the decode graph has no ${embedsName}`);
  inputs.push(...decodeInputs.filter((_, i) => decodeInputNames[i] !== embedsName));
  const pastName = decodeInputNames.find((n) => n.startsWith('past_'));
  if (!pastName) throw new Error('onnx: the decode graph has no past input');

  const outputs = decode.filter((f) => f.no === GRAPH.output).map((f) => fields(f.bytes));
  const outputNames = outputs.map((o) => nameOf(o, VALUE_INFO.name));
  const prefillOutputs = prefill.filter((f) => f.no === GRAPH.output).map((f) => nameOf(fields(f.bytes), VALUE_INFO.name));
  if (prefillOutputs.join() !== outputNames.join()) throw new Error('onnx: prefill and decode outputs differ');

  const thenBranch = branch(prefill, new Map());
  const elseBranch = branch(decode, rename);

  // Names of the outer graph; the branches must not define any of them.
  const PAST_LENGTH = 'vieneu_web_past_length';
  const IS_PREFILL = 'vieneu_web_is_prefill';
  const ZERO = 'vieneu_web_zero';
  const outer = new Set([
    ...inputs.map((f) => nameOf(fields(f.bytes), VALUE_INFO.name)),
    ...[...shared.values()].map((f) => nameOf(fields(f.bytes), TENSOR.name)),
    ...[PAST_LENGTH, IS_PREFILL, ZERO, ...outputNames.map((o) => o + MERGED_OUTPUT_SUFFIX)],
  ]);
  for (const b of [thenBranch, elseBranch])
    for (const n of definedNames(fields(b))) if (outer.has(n)) throw new Error(`onnx: ${n} is defined in both scopes`);

  const zero = ld(GRAPH.initializer, message(vi(TENSOR.dims, 1), vi(TENSOR.dataType, TENSOR.INT64), ld(TENSOR.name, ZERO), ld(TENSOR.rawData, new Uint8Array(8))));
  const graph = message(
    node('Shape', [pastName], [PAST_LENGTH], intAttr('start', 2), intAttr('end', 3)),
    node('Equal', [PAST_LENGTH, ZERO], [IS_PREFILL]),
    node(
      'If',
      [IS_PREFILL],
      outputNames.map((o) => o + MERGED_OUTPUT_SUFFIX),
      graphAttr('then_branch', thenBranch),
      graphAttr('else_branch', elseBranch),
    ),
    ld(GRAPH.name, 'vieneu_backbone'),
    ...[...shared.values()].map((f) => f.raw),
    zero,
    ...inputs.map((f) => f.raw),
    // Shapes as the decode graph declares them (symbolic sizes, so they fit the prefill too).
    ...outputs.map((o, i) => renamedOutput(o, outputNames[i] + MERGED_OUTPUT_SUFFIX)),
  );
  // The prefill model's header (IR version, opsets…) around the new graph.
  return concat(prefillTop.map((f) => (f.no === MODEL.graph ? ld(MODEL.graph, graph) : f.raw)));
}
