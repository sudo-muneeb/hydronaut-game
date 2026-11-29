#!/usr/bin/env python3
"""Independent check of the HYDNDQN binary format (format version 2, state schema 3, 56 inputs)
and the C++ NativeDQN engine.

Re-implements the format reader and the network from the written specification
(include/NativeDQN.hpp) using only struct/zlib/numpy -- no code shared with C++.
  1. Parses the header, verifies magic/version/dims/size/CRC-32, rejects NaN/Inf.
  2. Runs the 56-128-128-15 forward pass in float64 for random states.
  3. Runs the same states through native_infer_cli (the C++ engine) and compares
     Q-values and arg-max actions.
Usage: verify_format.py MODEL.bin native_infer_cli
"""
import struct, subprocess, sys, zlib
import numpy as np

path, cli = sys.argv[1], sys.argv[2]
raw = open(path, "rb").read()
assert len(raw) >= 52, "short file"
magic, version, dtype, layers = struct.unpack_from("<8sIII", raw, 0)
dims = struct.unpack_from("<4I", raw, 20)
payload_bytes, crc = struct.unpack_from("<QI", raw, 36)
(schema,) = struct.unpack_from("<I", raw, 48)
assert magic == b"HYDNDQN\x00", magic
assert (version, dtype, layers) == (2, 1, 3), (version, dtype, layers)
assert schema == 3, f"state schema {schema}, expected 3"
assert dims == (56, 128, 128, 15), dims
I = dims[0]
n = 128*I + 128 + 128*128 + 128 + 15*128 + 15
assert payload_bytes == 4 * n and len(raw) == 52 + 4 * n, (payload_bytes, len(raw))
payload = raw[52:]
assert zlib.crc32(payload) & 0xFFFFFFFF == crc, "CRC mismatch"
flat = np.frombuffer(payload, dtype="<f4")
assert np.isfinite(flat).all(), "non-finite weights"
o = 0
def take(*shape):
    global o
    c = int(np.prod(shape)); a = flat[o:o+c].astype(np.float64).reshape(shape); o += c; return a
w1, b1, w2, b2, w3, b3 = take(128,I), take(128), take(128,128), take(128), take(15,128), take(15)
assert o == n
print(f"format OK: v{version}, state schema {schema}, dims {dims}, {len(raw)} bytes, crc32 0x{crc:08x}")

rng = np.random.default_rng(1234)
states = rng.uniform(-1, 1, size=(500, I)).astype(np.float32)
states[0] = 0; states[1] = 1; states[2] = -1
inp = "\n".join(" ".join(repr(float(x)) for x in s) for s in states) + "\n"
out = subprocess.run([cli, path], input=inp, capture_output=True, text=True, check=True).stdout.strip().splitlines()
assert len(out) == len(states)
max_err = 0.0; max_q = 0.0; mism = 0
for s, line in zip(states, out):
    vals = line.split()
    q_cpp = np.array(vals[:15], dtype=np.float64); a_cpp = int(vals[15])
    h = np.maximum(0, w1 @ s.astype(np.float64) + b1)
    h = np.maximum(0, w2 @ h + b2)
    q = w3 @ h + b3
    max_err = max(max_err, float(np.abs(q - q_cpp).max())); max_q = max(max_q, float(np.abs(q).max()))
    if int(np.argmax(q)) != a_cpp:
        mism += 1
print(f"python float64 vs C++ float32: max|dQ| = {max_err:.3e} (max|Q| = {max_q:.1f}, "
      f"relative to max|Q| = {max_err / max(max_q, 1e-12):.2e}), action mismatches = {mism}/{len(states)}")
# float32 rounding noise scales with the activations: allow a few hundred ULP-equivalents
assert max_err <= 1e-5 * max(1.0, max_q), "C++ engine disagrees with the independent float64 implementation"
print("PASS")
