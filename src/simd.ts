// Two WebAssembly SIMD kernels, with their data in the module's memory (which JS reads too,
// so there is one copy). The module is a few hundred bytes, assembled here rather than
// shipped as a binary.
//
// - matvec: logits against the tied embedding tables. Every frame reads the whole audio
//   table (16 × 1024 × 768 floats, 50 MB) to score the 16 codebooks; the JS loop (model.ts
//   matvec) spends about as long on it as the backbone step, this several times less.
// - qgemv: one row times an int8 matrix, int32 sums (i32x4.dot_i16x8_s), for the int8
//   layers run here rather than in ONNX Runtime (acoustic.ts): 26 GMAC/s on one thread of
//   an M4, where ONNX Runtime Web's int8 MatMul reaches 9 (16 on two threads).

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
const [ADD, MUL, SHL, GE_U, LT_U, F32_ADD] = [[0x6a], [0x6c], [0x74], [0x4f], [0x49], [0x92]];
const [BLOCK, LOOP, END] = [[0x02, 0x40], [0x03, 0x40], [0x0b]];
const brIf = (depth: number) => [0x0d, depth];
const br = (depth: number) => [0x0c, depth];
const simd = (op: number, ...imm: number[]) => [0xfd, ...uleb(op), ...imm];
const v128Load = (offset: number) => simd(0x00, 4, ...uleb(offset)); // align 16
const v128Store = (offset: number) => simd(0x0b, 4, ...uleb(offset));
const [EXTEND_LOW, EXTEND_HIGH, DOT, I32X4_ADD] = [simd(0x87), simd(0x88), simd(0xba), simd(0xae)]; // i16x8.extend_*_i8x16_s, i32x4.dot_i16x8_s, i32x4.add
const V128_ZERO = simd(0x0c, ...new Array(16).fill(0));
const F32X4_ADD = simd(0xe4);
const F32X4_MUL = simd(0xe6);
const lane = (l: number) => simd(0x1f, l); // f32x4.extract_lane
const F32_STORE = [0x38, 2, 0]; // align 4, offset 0

// matvec(table, rows, h, vec, out, stride): out[r] = table[r] · vec for r < rows; rows of h
// floats `stride` bytes apart, h a multiple of 16; byte offsets. Four f32x4 accumulators.
const [TABLE, ROWS, H, VEC, OUT, STRIDE, ROW, STOP, P, V, BYTES, ROW_END, A0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
const A = [A0, A0 + 1, A0 + 2, A0 + 3];
const matvecBody = [
  ...vec([
    [6, I32], // ROW, STOP, P, V, BYTES, ROW_END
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
  ...get(ROW), ...get(BYTES), ...ADD, ...set(ROW_END),
  ...get(ROW), ...get(STRIDE), ...ADD, ...set(ROW), // the next row
  ...LOOP,
  ...A.flatMap((a, k) => [...get(a), ...get(P), ...v128Load(16 * k), ...get(V), ...v128Load(16 * k), ...F32X4_MUL, ...F32X4_ADD, ...set(a)]),
  ...get(P), ...i32(64), ...ADD, ...set(P),
  ...get(V), ...i32(64), ...ADD, ...set(V),
  ...get(P), ...get(ROW_END), ...LT_U, ...brIf(0),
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

// qgemv(x, w, out, k, blocks): out[n] = Σ_k x[k]·w[k][n] as int32, for n < 16·blocks.
// x: k/2 vectors, each an int16 pair (x[2i], x[2i+1]) four times (packX); w: int8, packed by
// packInt8: per group of 4 columns, per 4 rows, 16 bytes = the (row, row+1) pairs of the 4
// columns, then the (row+2, row+3) pairs. Four groups (16 columns) at a time, k a multiple of 4.
const [QX, QW, QOUT, QK, QBLOCKS, BLK, WP0, XP, WP, WS, XEND] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const ACC = [11, 12, 13, 14];
const [XA, XB, T] = [15, 16, 17];
const group = (j: number) => [
  ...get(ACC[j]),
  ...get(WP), ...v128Load(0), ...set(T),
  ...get(T), ...EXTEND_LOW, ...get(XA), ...DOT, ...I32X4_ADD,
  ...get(T), ...EXTEND_HIGH, ...get(XB), ...DOT, ...I32X4_ADD,
  ...set(ACC[j]),
  ...get(WP), ...get(WS), ...ADD, ...set(WP),
];
const qgemvBody = [
  ...vec([
    [6, I32], // BLK, WP0, XP, WP, WS, XEND
    [7, V128], // ACC ×4, XA, XB, T
  ]),
  ...get(QK), ...i32(4), ...MUL, ...set(WS), // bytes of a group of 4 columns
  ...get(QX), ...get(QK), ...i32(8), ...MUL, ...ADD, ...set(XEND),
  ...i32(0), ...set(BLK),
  ...BLOCK,
  ...LOOP,
  ...get(BLK), ...get(QBLOCKS), ...GE_U, ...brIf(1),
  ...ACC.flatMap((a) => [...V128_ZERO, ...set(a)]),
  ...get(QW), ...get(BLK), ...get(WS), ...MUL, ...i32(4), ...MUL, ...ADD, ...set(WP0),
  ...get(QX), ...set(XP),
  ...LOOP,
  ...get(XP), ...v128Load(0), ...set(XA),
  ...get(XP), ...v128Load(16), ...set(XB),
  ...get(WP0), ...set(WP),
  ...group(0), ...group(1), ...group(2), ...group(3),
  ...get(WP0), ...i32(16), ...ADD, ...set(WP0),
  ...get(XP), ...i32(32), ...ADD, ...set(XP),
  ...get(XP), ...get(XEND), ...LT_U, ...brIf(0),
  ...END,
  ...ACC.flatMap((a, j) => [...get(QOUT), ...get(BLK), ...i32(64), ...MUL, ...ADD, ...get(a), ...v128Store(16 * j)]),
  ...get(BLK), ...i32(1), ...ADD, ...set(BLK),
  ...br(0),
  ...END,
  ...END,
  ...END,
];

/** The module: imports its memory (env.memory), exports matvec and qgemv. */
export const MATVEC_WASM = Uint8Array.from([
  ...[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00],
  // types: 0 (i32 ×5) → (), 1 (i32 ×6) → ()
  ...section(1, vec([[0x60, ...vec(new Array(5).fill([I32])), ...vec([])], [0x60, ...vec(new Array(6).fill([I32])), ...vec([])]])),
  ...section(2, vec([[...str('env'), ...str('memory'), 0x02, 0x00, 1]])), // import memory, min 1 page
  ...section(3, vec([[1], [0]])), // matvec: type 1, qgemv: type 0
  ...section(7, vec([[...str('matvec'), 0x00, 0], [...str('qgemv'), 0x00, 1]])),
  ...section(10, vec([[...uleb(matvecBody.length), ...matvecBody], [...uleb(qgemvBody.length), ...qgemvBody]])),
]);

// ── The tables in WebAssembly memory ──────────────────────────────────────────────────

const PAGE = 65536;

/** Sizes of an arena's scratch space. */
export interface ArenaScratch {
  /** Longest of matvec's vectors (a multiple of 16). */
  h?: number;
  /** Most matvec results. */
  maxRows?: number;
  /** Most qgemv rows (k) and columns (n). */
  maxK?: number;
  maxN?: number;
}

/**
 * Arrays in one WebAssembly memory, and the kernels over them. Sized once: the memory never
 * grows, so the arrays stay valid.
 */
export class SimdArena {
  private readonly memory: WebAssembly.Memory;
  private readonly runMatvec: (table: number, rows: number, h: number, vec: number, out: number, stride: number) => void;
  private readonly runQgemv: (x: number, w: number, out: number, k: number, blocks: number) => void;
  private at = 0;
  private readonly end: number;
  private readonly vec: Float32Array;
  private readonly out: Float32Array;
  private readonly xPairs: Int16Array;
  private readonly qOut: Int32Array;

  /** Room for `bytes` of arrays (each aligned to 16 bytes: count 16 more each), plus scratch. */
  constructor(bytes: number, { h = 0, maxRows = 0, maxK = 0, maxN = 0 }: ArenaScratch = {}) {
    if (h % 16) throw new Error('simd: h must be a multiple of 16');
    this.end = bytes + (h + maxRows + maxN) * 4 + maxK * 8 + 4 * 16; // + room to align the scratch arrays
    const pages = Math.ceil(this.end / PAGE);
    this.memory = new WebAssembly.Memory({ initial: pages, maximum: pages }); // never grows
    const instance = new WebAssembly.Instance(new WebAssembly.Module(MATVEC_WASM), { env: { memory: this.memory } });
    this.runMatvec = instance.exports.matvec as SimdArena['runMatvec'];
    this.runQgemv = instance.exports.qgemv as SimdArena['runQgemv'];
    this.vec = this.alloc(h);
    this.out = this.alloc(maxRows);
    const x = this.bytes(maxK * 8);
    this.xPairs = new Int16Array(x, x.offset, maxK * 4);
    const q = this.bytes(maxN * 4);
    this.qOut = new Int32Array(q, q.offset, maxN);
  }

  private bytes(length: number): ArrayBuffer & { offset: number } {
    const at = Math.ceil(this.at / 16) * 16;
    if (at + length > this.end) throw new Error('simd: arena full');
    this.at = at + length;
    return Object.assign(this.memory.buffer, { offset: at });
  }

  /** A zeroed array of `length` floats in the arena. */
  alloc(length: number): Float32Array {
    const b = this.bytes(length * 4);
    return new Float32Array(b, b.offset, length);
  }

  /** A zeroed array of `length` int8 in the arena. */
  allocInt8(length: number): Int8Array {
    const b = this.bytes(length);
    return new Int8Array(b, b.offset, length);
  }

  /**
   * Same as model.ts matvec, with rows `stride` floats apart (default H, i.e. contiguous);
   * `table` must be an array of this arena, H a multiple of 16.
   */
  matvec(table: Float32Array, base: number, rows: number, H: number, vec: Float32Array, vo: number, out: Float32Array, stride = H): void {
    if (table.buffer !== this.memory.buffer) throw new Error('simd: table outside the arena');
    if (H % 16 || H > this.vec.length || rows > this.out.length) throw new Error('simd: sizes');
    this.vec.set(vec.subarray(vo, vo + H));
    this.runMatvec(table.byteOffset + base * 4, rows, H, this.vec.byteOffset, this.out.byteOffset, stride * 4);
    out.set(this.out.subarray(0, rows));
  }

  /** `w` (k × n int8, row-major, as ONNX stores a MatMul's B) laid out for qgemv, in the arena. */
  packInt8(w: Int8Array, k: number, n: number): Int8Array {
    if (k % 4 || n % 16) throw new Error('simd: qgemv needs k % 4 == 0 and n % 16 == 0');
    const out = this.allocInt8(k * n);
    let at = 0;
    for (let g = 0; g < n; g += 4)
      for (let r = 0; r < k; r += 4)
        for (const rr of [r, r + 2])
          for (let c = g; c < g + 4; c++) {
            out[at++] = w[rr * n + c];
            out[at++] = w[(rr + 1) * n + c];
          }
    return out;
  }

  /**
   * out[j] = Σ_i x[i]·w[i][j] (exact, int32) for one row `x` of k int16 values (|x| < 2^15,
   * so that two products fit an int32) and `w` packed by packInt8 (k × n).
   */
  qgemv(x: Int16Array, w: Int8Array, k: number, n: number, out: Int32Array): void {
    if (w.buffer !== this.memory.buffer) throw new Error('simd: weights outside the arena');
    if (k * 4 > this.xPairs.length || n > this.qOut.length || w.length !== k * n) throw new Error('simd: sizes');
    const p = this.xPairs;
    for (let i = 0; i < k; i += 2) {
      const at = i * 4;
      p[at] = p[at + 2] = p[at + 4] = p[at + 6] = x[i];
      p[at + 1] = p[at + 3] = p[at + 5] = p[at + 7] = x[i + 1];
    }
    this.runQgemv(p.byteOffset, w.byteOffset, this.qOut.byteOffset, k, n / 16);
    out.set(this.qOut.subarray(0, n));
  }
}
