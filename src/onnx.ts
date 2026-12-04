// Reading ONNX models without ONNX Runtime: their tensors (initializers and Constant nodes,
// with the place of the ones stored in an external file) and their nodes. The layers run
// here (acoustic.ts, backbone.ts) take their weights from the graphs this way.
//
// A minimal protocol-buffer reader, for the few fields of onnx.proto it needs.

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

const fromUtf8 = new TextDecoder();

const text = (f: Field) => fromUtf8.decode(f.bytes);
const first = (fs: Field[], no: number) => fs.find((f) => f.no === no);

// ── ONNX messages (onnx.proto field numbers) ─────────────────────────────────────────

const MODEL = { graph: 7 };
const GRAPH = { node: 1, initializer: 5 };
const NODE = { input: 1, output: 2, opType: 4, attribute: 5 };
const ATTR = { name: 1, t: 5 };
const TENSOR = { dims: 1, dataType: 2, name: 8, externalData: 13, dataLocation: 14, EXTERNAL: 1 };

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

// ── Reading tensors ───────────────────────────────────────────────────────────────────

/** A tensor of a model: its shape, ONNX data type, and little-endian bytes (as raw_data holds them). */
export interface OnnxTensor {
  dims: number[];
  /** onnx TensorProto.DataType: 1 float, 3 int8, 6 int32, 7 int64. */
  type: number;
  bytes: Uint8Array;
  /** For data in an external file: "location:offset:length"; `bytes` is then empty. */
  external: string | null;
}

const DATA = { float: 4, int32: 5, int64: 7, raw: 9 };
const BYTES_PER = { 1: 4, 3: 1, 6: 4, 7: 8 } as Record<number, number>;

/** Varints of a packed field (or one unpacked value), as the low 32 bits, signed. */
function varints32(f: Field): number[] {
  const out: number[] = [];
  const read = (buf: Uint8Array, at: number): number => {
    let v = 0;
    let shift = 0;
    for (;;) {
      const b = buf[at++];
      if (shift < 32) v |= (b & 0x7f) << shift;
      shift += 7;
      if (b < 0x80) {
        out.push(v | 0);
        return at;
      }
    }
  };
  if (f.wire === 0) {
    read(f.raw, readVarint(f.raw, 0)[1]); // the key, then the value
    return out;
  }
  for (let at = 0; at < f.bytes.length; ) at = read(f.bytes, at);
  return out;
}

function tensorOf(tensor: Field[]): OnnxTensor {
  const dims = tensor.filter((f) => f.no === TENSOR.dims).flatMap((f) => (f.wire === 0 ? [f.value] : varints32(f)));
  const type = first(tensor, TENSOR.dataType)?.value ?? 0;
  const external = externalKey(tensor);
  const raw = first(tensor, DATA.raw);
  let bytes = raw ? raw.bytes : new Uint8Array(0);
  if (!raw && !external) {
    const count = dims.reduce((a, b) => a * b, 1);
    const out = new Uint8Array(count * (BYTES_PER[type] ?? 0));
    const view = new DataView(out.buffer);
    if (type === 1) {
      // float_data: packed, or one fixed32 per field
      let i = 0;
      for (const f of tensor.filter((x) => x.no === DATA.float)) {
        const src = f.wire === 2 ? f.bytes : f.raw.subarray(f.raw.length - 4);
        out.set(src, i * 4);
        i += src.length / 4;
      }
    } else if (type === 3 || type === 6) {
      const values = tensor.filter((x) => x.no === DATA.int32).flatMap(varints32);
      values.forEach((v, i) => (type === 3 ? view.setInt8(i, v) : view.setInt32(i * 4, v, true)));
    } else if (count) throw new Error(`onnx: tensor type ${type} not supported`);
    bytes = out;
  }
  return { dims, type, bytes, external };
}

/** Every initializer and Constant node value of a model's main graph, by name. */
export function readTensors(model: Uint8Array): Map<string, OnnxTensor> {
  const graph = first(fields(model), MODEL.graph);
  if (!graph) throw new Error('onnx: no graph');
  const out = new Map<string, OnnxTensor>();
  for (const f of fields(graph.bytes)) {
    if (f.no === GRAPH.initializer) {
      const tensor = fields(f.bytes);
      out.set(nameOf(tensor, TENSOR.name), tensorOf(tensor));
    } else if (f.no === GRAPH.node) {
      const node = fields(f.bytes);
      if (nameOf(node, NODE.opType) !== 'Constant') continue;
      const value = node.filter((x) => x.no === NODE.attribute).map((x) => fields(x.bytes)).find((a) => nameOf(a, ATTR.name) === 'value');
      const t = value && first(value, ATTR.t);
      if (t) out.set(nameOf(node, NODE.output), tensorOf(fields(t.bytes)));
    }
  }
  return out;
}

/** The nodes of a model's main graph: op type, inputs, outputs. */
export function readNodes(model: Uint8Array): Array<{ op: string; inputs: string[]; outputs: string[] }> {
  const graph = first(fields(model), MODEL.graph);
  if (!graph) throw new Error('onnx: no graph');
  return fields(graph.bytes)
    .filter((f) => f.no === GRAPH.node)
    .map((f) => fields(f.bytes))
    .map((node) => ({
      op: nameOf(node, NODE.opType),
      inputs: node.filter((x) => x.no === NODE.input).map(text),
      outputs: node.filter((x) => x.no === NODE.output).map(text),
    }));
}
