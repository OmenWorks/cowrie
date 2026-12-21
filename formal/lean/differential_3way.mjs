// differential_3way.mjs — Lean 4 <-> Rust/WASM Differential Lockstep Oracle
//   (Lean 4.34 Native `cowrie-lean-oracle` <-> Rust/WASM `cowrie_core.wasm`)
//
// Verifies 1,664 deterministic & randomized differential vectors across all 9
// core wire/trust/lens/StatePage subsystems including real HMAC-SHA256 precedence!

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createCowrieWasm } from "../../wasm/cowrie.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const defaultLeanBin = path.resolve(__dirname, ".lake/build/bin/cowrie-lean-oracle");

function resolveDefaultWasmPath() {
  if (process.env.COWRIE_WASM_PATH && fs.existsSync(process.env.COWRIE_WASM_PATH)) {
    return process.env.COWRIE_WASM_PATH;
  }
  const targetCand = path.join(
    process.env.CARGO_TARGET_DIR || "/tmp/cowrie-cargo-target",
    "wasm32-unknown-unknown",
    "release",
    "cowrie_core.wasm"
  );
  if (fs.existsSync(targetCand)) return targetCand;
  return path.resolve(__dirname, "../../wasm/cowrie_core.wasm");
}

const leanBin = process.argv[2] || defaultLeanBin;
// Support both `<leanBin> <wasmPath>` and legacy 3-arg `<leanBin> <_ignored> <wasmPath>` invocations.
const wasmPath =
  (process.argv[3] && process.argv[3].endsWith(".wasm") ? process.argv[3] : null) ||
  process.argv[4] ||
  process.argv[3] ||
  resolveDefaultWasmPath();

const W = await createCowrieWasm(fs.readFileSync(wasmPath));

let rngState = 0x5EEDBEEF;
function randU32() {
  let x = rngState | 0;
  x ^= x << 13;
  x ^= x >>> 17;
  x ^= x << 5;
  rngState = x;
  return x >>> 0;
}

function encodeUvarint(nBig) {
  let n = BigInt(nBig);
  const out = [];
  while (true) {
    const b = Number(n & 0x7Fn);
    n >>= 7n;
    if (n !== 0n) out.push(b | 0x80);
    else { out.push(b); break; }
  }
  return out;
}

// Build a real 32,862-byte CWSP StatePage with optional real HMAC-SHA256 & controlled header validity
function makeStatePage(ctxTokens, fillByte, hmacFlag, macValid, hdrValid, hmacKeyStr) {
  const PAGE = 16384;
  const payload = new Uint8Array(64).fill(fillByte & 0xFF);

  const leafIn = new Uint8Array(1 + payload.length);
  leafIn[0] = 0x00;
  leafIn.set(payload, 1);
  const leafHex = W.sha256Hex(leafIn);
  const rootIn = new Uint8Array(2 + 32);
  rootIn[0] = 0x02;
  rootIn[1] = 0x01;
  for (let i = 0; i < 32; i++) rootIn[2 + i] = parseInt(leafHex.slice(2 * i, 2 * i + 2), 16);
  const stateShaHex = W.sha256Hex(rootIn);
  const stateShaBytes = new Uint8Array(32);
  for (let i = 0; i < 32; i++) stateShaBytes[i] = parseInt(stateShaHex.slice(2 * i, 2 * i + 2), 16);

  const tlIn = new Uint8Array(2 + 32);
  tlIn[0] = 0x03;
  tlIn[1] = 64;
  tlIn.set(stateShaBytes, 2);
  const tlHex = W.sha256Hex(tlIn);
  const emptyTreeHex = W.sha256Hex(new Uint8Array(0));

  const mrIn = new Uint8Array(1 + 1 + 32 + 1 + 32);
  mrIn[0] = 0x04;
  mrIn[1] = 0x00;
  for (let i = 0; i < 32; i++) mrIn[2 + i] = parseInt(emptyTreeHex.slice(2 * i, 2 * i + 2), 16);
  mrIn[34] = 0x01;
  for (let i = 0; i < 32; i++) mrIn[35 + i] = parseInt(tlHex.slice(2 * i, 2 * i + 2), 16);
  const mrHex = W.sha256Hex(mrIn);

  const total = PAGE + PAGE + 94;
  const buf = new Uint8Array(total);
  const dv = new DataView(buf.buffer);
  const encUtf8 = new TextEncoder();
  buf.set(encUtf8.encode("CWRF"), 0);
  buf[4] = 1;
  buf[5] = 14;
  // When hdrValid == false, set invalid shard flags = 3 -> ERR_INVALID_CONTRACT
  dv.setUint16(6, hdrValid ? 1 : 3, true);
  dv.setUint32(8, 0, true);
  dv.setUint32(12, 1, true);
  dv.setBigUint64(16, 64n, true);
  dv.setBigUint64(24, 276n, true);
  dv.setBigUint64(32, BigInt(PAGE), true);
  dv.setBigUint64(40, BigInt(PAGE), true);
  dv.setBigUint64(48, BigInt(2 * PAGE), true);

  buf.set(encUtf8.encode("CWSP"), 64);
  dv.setUint32(68, ctxTokens, true);
  buf[72] = 1;
  buf[73] = 2;
  buf[74] = 1;
  buf[75] = hmacFlag;
  dv.setBigUint64(80, BigInt(PAGE), true);
  dv.setBigUint64(88, BigInt(payload.length), true);
  buf.set(encUtf8.encode("a".repeat(64)), 96);
  buf.set(encUtf8.encode("b".repeat(64)), 160);
  buf.set(encUtf8.encode(stateShaHex), 224);
  buf.set(encUtf8.encode("wasm-v1"), 288);
  dv.setUint16(304, 1, true);

  if (hmacFlag === 1) {
    const mac = crypto.createHmac("sha256", hmacKeyStr).update(buf.subarray(0, 308)).digest();
    if (!macValid) mac[0] ^= 0xFF;
    buf.set(mac, 308);
  }

  buf.set(payload, PAGE);

  const foff = 2 * PAGE;
  dv.setBigUint64(foff, BigInt(PAGE), true);
  dv.setBigUint64(foff + 8, BigInt(payload.length), true);
  buf.set(stateShaBytes, foff + 16);
  buf[foff + 48] = 0x12;
  buf[foff + 49] = 0x20;
  for (let i = 0; i < 32; i++) buf[foff + 50 + i] = parseInt(mrHex.slice(2 * i, 2 * i + 2), 16);
  dv.setBigUint64(foff + 82, BigInt(foff), true);
  buf.set(encUtf8.encode("CWRF"), foff + 90);
  return buf;
}

const cmds = [];
const checks = [];
const breakdown = {
  propagate: 0,
  header_meta_byte: 0,
  sanitize_6sym: 0,
  r2_compact: 0,
  wire_int: 0,
  f64_bits: 0,
  map_keys: 0,
  sp_precedence_all16: 0,
  zigzag64_lean_wasm: 0,
};

// Mixed authority bases covering clean, untrusted, synth, mixed low bits, and tainted
const AUTH_BASES = [0x01, 0x02, 0x03, 0x04, 0x05, 0x08, 0x09, 0x0F, 0x81, 0x82, 0x83, 0x84, 0x88, 0x8F];

// 1. 300 Lean <-> WASM PROPAGATE vectors (Lean UInt8 <-> WASM u8)
for (let t = 0; t < 300; t++) {
  const base = AUTH_BASES[randU32() % AUTH_BASES.length];
  const n = randU32() % 6;
  const ps = [];
  for (let i = 0; i < n; i++) ps.push(AUTH_BASES[randU32() % AUTH_BASES.length]);
  const wByte = W.propagateAuthority(base, ps);
  const wT = W.isTainted(wByte);
  cmds.push(["PROPAGATE", String(base), ...ps.map(String)].join(" "));
  checks.push({ kind: "propagate", expected: `${wByte} ${wT ? 1 : 0}` });
  breakdown.propagate++;
}

// 2. 100 Lean <-> WASM HEADER_META_BYTE vectors (Lean UInt8 `isValidHeaderMetaByte` <-> WASM)
for (let t = 0; t < 100; t++) {
  const low4 = t % 17;
  const res3 = (t >>> 2) % 3;
  const epi = t % 5;
  const flags = (t % 7 === 0) ? 1 : 0;
  const authByte = ((t % 2 === 0) ? 0x80 : 0) | ((res3 & 7) << 4) | (low4 & 0xF);
  const fr = new Uint8Array([0x43, 0x4F, 0x57, 0x52, 0x01, authByte, epi, flags, 0x00, 0x40]);
  let wOk = false;
  try { W.verifyFrame(fr); wOk = true; } catch { wOk = false; }
  cmds.push(`HEADER_META_BYTE ${authByte} ${epi} ${flags}`);
  checks.push({ kind: "header_meta_byte", expected: wOk ? "1" : "0" });
  breakdown.header_meta_byte++;
}

// 3. 300 Lean <-> WASM 6-symbol MEALY SANITIZE vectors
const SYM_MAP = [
  ["<", "L"],
  [">", "G"],
  ["|", "P"],
  ["\\", "E"],
  ["\u200B", "H"],
  ["\u202E", "H"],
  ["\u061C", "H"],
  ["A", "O"],
  ["E", "O"],
];
function strToCodes(s) {
  if (s.length === 0) return "-";
  let out = "";
  for (const ch of s) {
    if (ch === "<") out += "L";
    else if (ch === ">") out += "G";
    else if (ch === "|") out += "P";
    else if (ch === "\\") out += "E";
    else if (ch === "\u200B" || ch === "\u202E" || ch === "\u061C") out += "H";
    else out += "O";
  }
  return out;
}
for (let t = 0; t < 300; t++) {
  const len = 1 + (randU32() % 24);
  let s = "";
  let codeIn = "";
  for (let i = 0; i < len; i++) {
    const [ch, cd] = SYM_MAP[randU32() % SYM_MAP.length];
    s += ch;
    codeIn += cd;
  }
  const frame = W.encodeJson({ m: s }, 0x04, 0x01);
  const r2 = W.projectLens(frame, "r2");
  const body = r2.trimEnd().split("\n").slice(1, -1).join("\n");
  assert.equal(body.startsWith("m: "), true);
  const wCodes = strToCodes(body.slice(3));
  cmds.push(`SANITIZE ${codeIn}`);
  checks.push({ kind: "sanitize_6sym", expected: wCodes });
  breakdown.sanitize_6sym++;
}

// 4. 84 Lean <-> WASM R2_COMPACT vectors covering ALL 14 authority variants incl. mixed low bits
for (let t = 0; t < 84; t++) {
  const auth = AUTH_BASES[t % AUTH_BASES.length];
  const frame = W.encodeJson({ x: t }, auth, 0x01);
  const wMode = W.projectR2Compact(frame).startsWith("[@") ? "compact" : "fence";
  cmds.push(`R2_COMPACT ${auth}`);
  checks.push({ kind: "r2_compact", expected: wMode });
  breakdown.r2_compact++;
}

// 5. 300 Lean <-> WASM WIRE_INT vectors
for (let t = 0; t < 300; t++) {
  const kind = t % 4;
  const val = randU32() % 260;
  let kName, raw;
  const hdr = [0x43, 0x4F, 0x57, 0x52, 0x01, 0x02, 0x01, 0x00, 0x00];
  if (kind === 0) {
    const n = val % 128;
    kName = "WFix";
    raw = new Uint8Array([...hdr, 0x40 + n]);
    cmds.push(`WIRE_INT ${kName} 128 160 ${n}`);
  } else if (kind === 1) {
    kName = "WTagIntPos";
    raw = new Uint8Array([...hdr, 0x03, ...encodeUvarint(BigInt(val) << 1n)]);
    cmds.push(`WIRE_INT ${kName} 128 160 ${val}`);
  } else if (kind === 2) {
    kName = "WTagIntNeg";
    raw = new Uint8Array([...hdr, 0x03, ...encodeUvarint((BigInt(val) << 1n) | 1n)]);
    cmds.push(`WIRE_INT ${kName} 128 160 ${val}`);
  } else {
    kName = "WTagUint";
    const realU = BigInt(val) < 160n ? BigInt(val) : (1n << 63n) + (BigInt(val) - 160n);
    raw = new Uint8Array([...hdr, 0x09, ...encodeUvarint(realU)]);
    cmds.push(`WIRE_INT ${kName} 128 160 ${val}`);
  }
  let wOk = false;
  try { W.verifyFrame(raw); wOk = true; } catch { wOk = false; }
  checks.push({ kind: "wire_int", expected: wOk ? "1" : "0" });
  breakdown.wire_int++;
}

// 6. 100 Lean <-> WASM IEEE-754 F64_BITS vectors
const F64_CASES = [
  [0x0000_0000_0000_0000n, 0x0000_0000_0000_0000n],
  [0x8000_0000_0000_0000n, 0x0000_0000_0000_0000n],
  [0x3FF0_0000_0000_0000n, 0x3FF0_0000_0000_0000n],
  [0xBFF8_0000_0000_0000n, 0xBFF8_0000_0000_0000n],
  [0x7FF0_0000_0000_0000n, 0x7FF0_0000_0000_0000n],
  [0xFFF0_0000_0000_0000n, 0xFFF0_0000_0000_0000n],
  [0x7FF8_0000_0000_0000n, 0x7FF8_0000_0000_0000n],
  [0x7FF8_0000_0000_0001n, 0x7FF8_0000_0000_0000n],
  [0xFFF8_0000_0000_0000n, 0x7FF8_0000_0000_0000n],
  [0x7FF0_0000_0000_0001n, 0x7FF8_0000_0000_0000n],
];
for (let t = 0; t < 100; t++) {
  const [bits, expCanon] = F64_CASES[t % F64_CASES.length];
  const raw = new Uint8Array(18);
  raw.set([0x43, 0x4F, 0x57, 0x52, 0x01, 0x02, 0x01, 0x00, 0x00, 0x04], 0);
  new DataView(raw.buffer).setBigUint64(10, bits, true);
  let wOk = false;
  try { W.verifyFrame(raw); wOk = true; } catch { wOk = false; }
  cmds.push(`F64_BITS ${bits.toString()}`);
  checks.push({ kind: "f64_bits", expected: `${expCanon.toString()} ${wOk ? 1 : 0}` });
  breakdown.f64_bits++;
}

// 7. 200 Lean <-> WASM MAP_KEYS vectors
for (let t = 0; t < 200; t++) {
  const nkeys = 1 + (randU32() % 5);
  const len = randU32() % (nkeys + 2);
  const ks = [];
  for (let i = 0; i < len; i++) ks.push(randU32() % (nkeys + 1));
  const bytes = [0x43, 0x4F, 0x57, 0x52, 0x01, 0x02, 0x01, 0x00, ...encodeUvarint(nkeys)];
  for (let i = 0; i < nkeys; i++) {
    const s = `k${String(i).padStart(2, "0")}`;
    bytes.push(s.length, ...Buffer.from(s, "utf8"));
  }
  bytes.push(0x08, ...encodeUvarint(ks.length));
  for (const k of ks) bytes.push(...encodeUvarint(k), 0x41);
  let wOk = false;
  try { W.verifyFrame(new Uint8Array(bytes)); wOk = true; } catch { wOk = false; }
  cmds.push(["MAP_KEYS", String(nkeys), ...ks.map(String)].join(" "));
  checks.push({ kind: "map_keys", expected: wOk ? "1" : "0" });
  breakdown.map_keys++;
}

// 8. 160 Lean <-> WASM StatePage HMAC-first error precedence vectors (`L36` / `F13`):
//    Full 32-state Cartesian product (hasKey x hmacFlag 0..3 x macValid x hdrValid) x 5
//    verified live against REAL WASM `verifyStatePageBytes` (real HMAC-SHA256!) <-> Lean!
const SP_KEY = "cowrie-lean-wasm-hmac-secret-key";
for (let t = 0; t < 160; t++) {
  const hk = (t & 1) === 1;
  const hf = (t >>> 1) & 3;
  const mv = ((t >>> 3) & 1) === 1;
  const hv = ((t >>> 4) & 1) === 1;
  const sp = makeStatePage(64 + t, 0x33, hf, mv, hv, SP_KEY);
  let wErr = "SpOk";
  try {
    W.verifyStatePageBytes(sp, hk ? SP_KEY : null, true);
  } catch (e) {
    if (e.code === "ERR_AUTH_MAC_MISMATCH") wErr = "SpAuthMacMismatch";
    else if (e.code === "ERR_NON_CANONICAL_FLAGS") wErr = "SpNonCanonicalFlags";
    else wErr = "SpInvalidContract";
  }
  cmds.push(`SP_PRECEDENCE ${hk ? 1 : 0} ${hf} ${mv ? 1 : 0} ${hv ? 1 : 0}`);
  checks.push({ kind: "sp_precedence_all16", expected: wErr });
  breakdown.sp_precedence_all16++;
}

// 9. 120 Lean Int64 ZigZag <-> WASM TAG_INT exact wire encoding (incl. i64::MIN / i64::MAX!)
const ZIGZAG_EDGE = [0n, 1n, -1n, 2n, -2n, 127n, 128n, -128n, 9007199254740991n, -9007199254740991n, -(1n << 63n), (1n << 63n) - 1n];
for (let t = 0; t < 120; t++) {
  const iv = t < ZIGZAG_EDGE.length ? ZIGZAG_EDGE[t] : BigInt((randU32() | 0)) * 1000003n;
  const zz = iv >= 0n ? (iv << 1n) : ((-iv - 1n) << 1n) | 1n;
  if (iv < 0n || iv >= 128n) {
    const raw = new Uint8Array([0x43, 0x4F, 0x57, 0x52, 0x01, 0x02, 0x01, 0x00, 0x00, 0x03, ...encodeUvarint(zz)]);
    W.verifyFrame(raw);
    assert.equal(W.decodeToJson(raw), iv.toString());
  }
  cmds.push(`ZIGZAG ${iv.toString()}`);
  checks.push({ kind: "zigzag64_lean_wasm", expected: `${zz.toString()} ${iv.toString()}` });
  breakdown.zigzag64_lean_wasm++;
}

// Execute entire batch through compiled native Lean 4 binary in one shot!
const t0 = performance.now();
const proc = spawnSync(leanBin, [], {
  input: cmds.join("\n") + "\n",
  encoding: "utf8",
  maxBuffer: 32 * 1024 * 1024,
});
const leanMs = performance.now() - t0;
assert.equal(proc.status, 0, `cowrie-lean-oracle exited ${proc.status}: ${proc.stderr}`);

const lines = proc.stdout.trimEnd().split("\n");
assert.equal(lines.length, checks.length, `Lean oracle line count mismatch: got ${lines.length} vs ${checks.length}`);

for (let i = 0; i < checks.length; i++) {
  assert.equal(
    lines[i],
    checks[i].expected,
    `LOCKSTEP MISMATCH at vector #${i} (${checks[i].kind}) cmd='${cmds[i]}': lean='${lines[i]}' vs expected='${checks[i].expected}'`
  );
}

console.log(JSON.stringify({
  lean_wasm_lockstep: "PASS",
  total_vectors: checks.length,
  disagreements: 0,
  lean_native_oracle_ms: Number(leanMs.toFixed(2)),
  breakdown,
}));
