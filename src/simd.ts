// Logits against the tied embedding tables with WebAssembly SIMD. Every frame reads the
// whole audio table (16 × 1024 × 768 floats, 50 MB) to score the 16 codebooks; the JS loop
// (model.ts matvec) spends about as long on it as the backbone step, this several times less.
//
// The tables live in the module's memory, which JS reads too (Embedder), so there is one
// copy. The module is a few hundred bytes, assembled here rather than shipped as a binary.

// ── Assembling the module ─────────────────────────────────────────────────────────────

const uleb = (n: number): number[] => {
  const out: number[] = [];
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n) b |= 0x80;
    out.push(b);
  } while (n);
  return out;
};
const sleb = (n: number): number[] => {
  const out: number[] = [];
  for (;;) {
    const b = n & 0x7f;
    n >>= 7;
    if ((n === 0 && !(b & 0x40)) || (n === -1 && b & 0x40)) return [...out, b];
    out.push(b | 0x80);
  }
};
const vec = (items: number[][]) => [...uleb(items.length), ...items.flat()];
const str = (s: string) => vec([...s].map((c) => [c.charCodeAt(0)]));
const section = (id: number, body: number[]) => [id, ...uleb(body.length), ...body];

const I32 = 0x7f;
const V128 = 0x7b;
const get = (i: number) => [0x20, i];
const set = (i: number) => [0x21, i];
const i32 = (n: number) => [0x41, ...sleb(n)];
const [ADD, SHL, GE_U, LT_U, F32_ADD] = [[0x6a], [0x74], [0x4f], [0x49], [0x92]];
const [BLOCK, LOOP, END] = [[0x02, 0x40], [0x03, 0x40], [0x0b]];
const brIf = (depth: number) => [0x0d, depth];
const br = (depth: number) => [0x0c, depth];
const simd = (op: number, ...imm: number[]) => [0xfd, ...uleb(op), ...imm];
const v128Load = (offset: number) => simd(0x00, 4, ...uleb(offset)); // align 16
const V128_ZERO = simd(0x0c, ...new Array(16).fill(0));
const F32X4_ADD = simd(0xe4);
const F32X4_MUL = simd(0xe6);
const lane = (l: number) => simd(0x1f, l); // f32x4.extract_lane
const F32_STORE = [0x38, 2, 0]; // align 4, offset 0

// matvec(table, rows, h, vec, out): out[r] = table[r] · vec for r < rows; rows of h floats,
// h a multiple of 16; byte offsets. Four f32x4 accumulators per row.
const [TABLE, ROWS, H, VEC, OUT, ROW, STOP, P, V, BYTES, A0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const A = [A0, A0 + 1, A0 + 2, A0 + 3];
const body = [
  ...vec([
    [5, I32], // ROW, STOP, P, V, BYTES
    [4, V128], // A0..A3
  ]),
  ...get(H), ...i32(2), ...SHL, ...set(BYTES),
  ...get(TABLE), ...set(ROW),
  ...get(OUT), ...get(ROWS), ...i32(2), ...SHL, ...ADD, ...set(STOP),
  ...BLOCK,
  ...LOOP,
  ...get(OUT), ...get(STOP), ...GE_U, ...brIf(1),
  ...A.flatMap((a) => [...V128_ZERO, ...set(a)]),
  ...get(ROW), ...set(P),
  ...get(VEC), ...set(V),
  ...get(ROW), ...get(BYTES), ...ADD, ...set(ROW), // ROW: the end of this row
  ...LOOP,
  ...A.flatMap((a, k) => [...get(a), ...get(P), ...v128Load(16 * k), ...get(V), ...v128Load(16 * k), ...F32X4_MUL, ...F32X4_ADD, ...set(a)]),
  ...get(P), ...i32(64), ...ADD, ...set(P),
  ...get(V), ...i32(64), ...ADD, ...set(V),
  ...get(P), ...get(ROW), ...LT_U, ...brIf(0),
  ...END,
  ...get(A[0]), ...get(A[1]), ...F32X4_ADD, ...get(A[2]), ...get(A[3]), ...F32X4_ADD, ...F32X4_ADD, ...set(A[0]),
  ...get(OUT),
  ...get(A[0]), ...lane(0), ...get(A[0]), ...lane(1), ...F32_ADD, ...get(A[0]), ...lane(2), ...get(A[0]), ...lane(3), ...F32_ADD, ...F32_ADD,
  ...F32_STORE,
  ...get(OUT), ...i32(4), ...ADD, ...set(OUT),
  ...br(0),
  ...END,
  ...END,
  ...END,
];

/** The module: imports its memory (env.memory), exports matvec. */
export const MATVEC_WASM = Uint8Array.from([
  ...[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00],
  ...section(1, vec([[0x60, ...vec([[I32], [I32], [I32], [I32], [I32]]), ...vec([])]])), // type: (i32 ×5) → ()
  ...section(2, vec([[...str('env'), ...str('memory'), 0x02, 0x00, 1]])), // import memory, min 1 page
  ...section(3, vec([[0]])), // function 0 has type 0
  ...section(7, vec([[...str('matvec'), 0x00, 0]])), // export it
  ...section(10, vec([[...uleb(body.length), ...body]])),
]);

// ── The tables in WebAssembly memory ──────────────────────────────────────────────────

const PAGE = 65536;

/**
 * Float arrays in one WebAssembly memory, and matvec over them. Sized once: the memory
 * never grows, so the arrays stay valid.
 */
export class SimdArena {
  private readonly memory: WebAssembly.Memory;
  private readonly run: (table: number, rows: number, h: number, vec: number, out: number) => void;
  private at = 0;
  private readonly end: number;
  private readonly vec: Float32Array;
  private readonly out: Float32Array;

  /** Room for `floats` floats of tables, plus scratch for vectors of `h` and up to `maxRows` results. */
  constructor(floats: number, h: number, maxRows: number) {
    if (h % 16) throw new Error('simd: h must be a multiple of 16');
    this.end = (floats + h + maxRows) * 4 + 64; // + room to align the scratch arrays
    const pages = Math.ceil(this.end / PAGE);
    this.memory = new WebAssembly.Memory({ initial: pages, maximum: pages }); // never grows
    const instance = new WebAssembly.Instance(new WebAssembly.Module(MATVEC_WASM), { env: { memory: this.memory } });
    this.run = instance.exports.matvec as SimdArena['run'];
    this.vec = this.alloc(h);
    this.out = this.alloc(maxRows);
  }

  /** A zeroed array of `length` floats in the arena. */
  alloc(length: number): Float32Array {
    const at = Math.ceil(this.at / 16) * 16;
    if (at + length * 4 > this.end) throw new Error('simd: arena full');
    this.at = at + length * 4;
    return new Float32Array(this.memory.buffer, at, length);
  }

  /** Same as model.ts matvec; `table` must be an array of this arena. */
  matvec(table: Float32Array, base: number, rows: number, H: number, vec: Float32Array, vo: number, out: Float32Array): void {
    if (table.buffer !== this.memory.buffer) throw new Error('simd: table outside the arena');
    if (H !== this.vec.length || rows > this.out.length) throw new Error('simd: sizes');
    this.vec.set(vec.subarray(vo, vo + H));
    this.run(table.byteOffset + base * 4, rows, H, this.vec.byteOffset, this.out.byteOffset);
    out.set(this.out.subarray(0, rows));
  }
}
