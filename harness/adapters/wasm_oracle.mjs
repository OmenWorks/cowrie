#!/usr/bin/env node
/**
 * Persistent JSONL wrapper around the existing wasm32-unknown-unknown build (`cowrie_core.wasm`)
 * via `wasm/cowrie.mjs`.
 *
 * Usage: node harness/adapters/wasm_oracle.mjs <path-to-cowrie_core.wasm>
 *
 * Protocol (stdin -> stdout, one JSON object per line):
 *   {"ping": true}     -> {"ready": true}
 *   {"hex": "<bytes>"} -> {"code": <int|null>, "cid_hex": <str|null>, "bytes_hex": <str|null>}
 */

import fs from "node:fs";
import readline from "node:readline";
import { createCowrieWasm, CowrieWasmError, fromHex, toHex } from "../../wasm/cowrie.mjs";

const wasmPath = process.argv[2];
if (!wasmPath || !fs.existsSync(wasmPath)) {
  process.stderr.write(`WASM binary not found: ${wasmPath || "<unset>"}\n`);
  process.exit(2);
}

const W = await createCowrieWasm(fs.readFileSync(wasmPath));

function asciiAt(u8, off, len) {
  if (u8.length < off + len) return "";
  let s = "";
  for (let i = 0; i < len; i++) s += String.fromCharCode(u8[off + i]);
  return s;
}

function evalStatePage(u8, hmacKey) {
  try {
    W.verifyStatePageBytes(u8, hmacKey, true);
    return { code: 0, cid_hex: null, bytes_hex: null };
  } catch (e) {
    if (e instanceof CowrieWasmError) {
      return { code: e.rc, cid_hex: null, bytes_hex: null };
    }
    return { code: 33, cid_hex: null, bytes_hex: null, error: String(e) };
  }
}

function evalShard(u8) {
  try {
    const res = W.verifyShard(u8);
    return { code: 0, cid_hex: res.rootHex, bytes_hex: null };
  } catch (e) {
    if (e instanceof CowrieWasmError) {
      return { code: e.rc, cid_hex: null, bytes_hex: null };
    }
    return { code: 33, cid_hex: null, bytes_hex: null, error: String(e) };
  }
}

function evalFrame(u8) {
  try {
    const res = W.verifyFrame(u8);
    let bytesHex = null;
    try {
      const j = W.decodeToJson(u8);
      const reenc = W.encodeJson(j, res.authority, res.epistemic);
      bytesHex = toHex(reenc);
    } catch (reErr) {
      // Only tolerate depth-64 JSON sentinel wrapper (+1 depth) on re-encode; surface any other mismatch.
      if (!(reErr instanceof CowrieWasmError && reErr.rc === 17)) {
        if (reErr instanceof CowrieWasmError) {
          return {
            code: reErr.rc,
            cid_hex: null,
            bytes_hex: null,
            error: `verifyFrame OK but decode/re-encode failed: ${reErr.code}`,
          };
        }
        return { code: 33, cid_hex: null, bytes_hex: null, error: String(reErr) };
      }
    }
    return { code: 0, cid_hex: res.cidHex, bytes_hex: bytesHex };
  } catch (e) {
    if (e instanceof CowrieWasmError) {
      return { code: e.rc, cid_hex: null, bytes_hex: null };
    }
    return { code: 33, cid_hex: null, bytes_hex: null, error: String(e) };
  }
}

function evalBytes(u8, container, hmacKey) {
  if (container === "cwsp") return evalStatePage(u8, hmacKey);
  if (container === "cwrf") return evalShard(u8);
  if (container === "cowr") return evalFrame(u8);
  if (container === "cwal") {
    return { code: null, cid_hex: null, bytes_hex: null };
  }

  // Auto-sniff dispatch (Phase 1 compatibility)
  // 1. CWSP StatePage shard (CWRF START or EOF magic + CWSP at offset 64)
  if (
    u8.length >= 68 &&
    (asciiAt(u8, 0, 4) === "CWRF" || asciiAt(u8, u8.length - 4, 4) === "CWRF") &&
    asciiAt(u8, 64, 4) === "CWSP"
  ) {
    return evalStatePage(u8, hmacKey);
  }

  // 2. CWRF Shard (START magic or intact EOF trailer magic for bad-START-magic shard tests)
  if (
    (u8.length >= 4 && asciiAt(u8, 0, 4) === "CWRF") ||
    (u8.length >= 76 && asciiAt(u8, 0, 4) !== "COWR" && asciiAt(u8, u8.length - 4, 4) === "CWRF")
  ) {
    return evalShard(u8);
  }

  // 3. COWR Plane A Frame
  return evalFrame(u8);
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (rawLine) => {
  const line = rawLine.trim();
  if (!line) return;
  const req = JSON.parse(line);
  if (req.ping) {
    process.stdout.write(JSON.stringify({ ready: true }) + "\n");
    return;
  }
  const u8 = fromHex(req.hex);
  const hmacKey = req.hmac_key_hex ? fromHex(req.hmac_key_hex) : null;
  const out = evalBytes(u8, req.container || null, hmacKey);
  process.stdout.write(JSON.stringify(out) + "\n");
});
