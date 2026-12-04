import { describe, expect, it } from 'vitest';
import { readNodes, readTensors } from '../src/onnx';

// A tiny ONNX model, written field by field (onnx.proto numbers).
const varint = (n: bigint): number[] => {
  const out: number[] = [];
  let v = BigInt.asUintN(64, n);
  do {
    let b = Number(v & 0x7fn);
    v >>= 7n;
    if (v) b |= 0x80;
    out.push(b);
  } while (v);
  return out;
};
const key = (no: number, wire: number) => varint(BigInt(no * 8 + wire));
const ld = (no: number, payload: number[] | string) => {
  const bytes = typeof payload === 'string' ? [...new TextEncoder().encode(payload)] : payload;
  return [...key(no, 2), ...varint(BigInt(bytes.length)), ...bytes];
};
const vi = (no: number, n: number) => [...key(no, 0), ...varint(BigInt(n))];
const packed = (values: number[]) => values.flatMap((v) => varint(BigInt(v)));
const f32 = (values: number[]) => [...new Uint8Array(Float32Array.from(values).buffer)];

const model = Uint8Array.from(
  ld(7, [
    // Constant node: int8 raw_data, packed dims
    ...ld(1, [...ld(2, 'c'), ...ld(4, 'Constant'), ...ld(5, [...ld(1, 'value'), ...ld(5, [...ld(1, packed([2])), ...vi(2, 3), ...ld(9, [0xff, 5])])])]),
    ...ld(1, [...ld(1, 'a'), ...ld(1, 'c'), ...ld(2, 'y'), ...ld(4, 'Add')]),
    // float_data, an unpacked dim
    ...ld(5, [...vi(1, 3), ...vi(2, 1), ...ld(8, 'w'), ...ld(4, f32([1.5, -2, 0.25]))]),
    // int8 in int32_data, packed varints (a negative one takes 10 bytes)
    ...ld(5, [...ld(1, packed([2])), ...vi(2, 3), ...ld(8, 'z'), ...ld(5, packed([-1, 7]))]),
    // external data
    ...ld(5, [
      ...ld(1, packed([4])),
      ...vi(2, 1),
      ...ld(8, 'ext'),
      ...ld(13, [...ld(1, 'location'), ...ld(2, 'x.data')]),
      ...ld(13, [...ld(1, 'offset'), ...ld(2, '16')]),
      ...ld(13, [...ld(1, 'length'), ...ld(2, '16')]),
      ...vi(14, 1),
    ]),
  ]),
);

describe('readTensors', () => {
  const tensors = readTensors(model);

  it('reads raw_data, float_data and int32_data, and Constant nodes', () => {
    const w = tensors.get('w')!;
    expect(w.dims).toEqual([3]);
    expect([...new Float32Array(w.bytes.slice().buffer)]).toEqual([1.5, -2, 0.25]);
    const z = tensors.get('z')!;
    expect([...new Int8Array(z.bytes.buffer, z.bytes.byteOffset, 2)]).toEqual([-1, 7]);
    const c = tensors.get('c')!;
    expect(c.dims).toEqual([2]);
    expect([...new Int8Array(c.bytes.buffer, c.bytes.byteOffset, 2)]).toEqual([-1, 5]);
  });

  it('says where external data is, without reading it', () => {
    const ext = tensors.get('ext')!;
    expect(ext.external).toBe('x.data:16:16');
    expect(ext.bytes.length).toBe(0);
  });
});

describe('readNodes', () => {
  it('lists the nodes in order with their inputs and outputs', () => {
    expect(readNodes(model)).toEqual([
      { op: 'Constant', inputs: [], outputs: ['c'] },
      { op: 'Add', inputs: ['a', 'c'], outputs: ['y'] },
    ]);
  });
});
