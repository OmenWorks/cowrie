#!/usr/bin/env node
/**
 * Hostile Adversarial, Edge-Case & Zero-Dependency Verification Suite for:
 *   - `wasm/cowrie.mjs` + `cowrie_core.wasm`
 *   - `wasm/mcp-mediator.mjs` (pure Web-Standard MCP capability & taint mediator)
 *   - `adapters/cloudflare-workers/src/worker.mjs` + `CowrieMcpSessionDO`
 */

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  AUTH_UNTRUSTED_EXT,
  AUTH_VERIFIED_TOOL,
  createCowrieWasm,
  fromHex,
  toHex,
} from "./cowrie.mjs";
import {
  CowrieMcpMediator,
  DEFAULT_VIRTUALIZE_BYTES,
  findSecretPath,
  isSecretPath,
  parseStrictJson,
} from "./mcp-mediator.mjs";
import { openDurableNonceCallbacks } from "./mcp-proxy.mjs";
import { createCowrieSessionDO, createCowrieWorker } from "../adapters/cloudflare-workers/src/worker.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const wasmPath =
  process.env.COWRIE_WASM_PATH ||
  path.join(
    process.env.CARGO_TARGET_DIR || "/tmp/cowrie-cargo-target",
    "wasm32-unknown-unknown",
    "release",
    "cowrie_core.wasm"
  );

const wasmBytes = new Uint8Array(fs.readFileSync(wasmPath));
const wasmMod = new WebAssembly.Module(wasmBytes);

// =========================================================================
// 1. ZERO-DEPENDENCY & PURE WEB-STANDARD ISOLATION AUDIT
// =========================================================================
assert.equal(WebAssembly.Module.imports(wasmMod).length, 0, "cowrie_core.wasm MUST have zero host imports");

for (const rel of ["wasm/cowrie.mjs", "wasm/mcp-mediator.mjs", "adapters/cloudflare-workers/src/worker.mjs"]) {
  const src = fs.readFileSync(path.join(repoRoot, rel), "utf8");
  assert.ok(!/from\s+["']node:/.test(src), `${rel} must NOT import node:* modules (breaks Cloudflare Workers without nodejs_compat)`);
  assert.ok(!/\bBuffer\./.test(src), `${rel} must NOT rely on Node Buffer global (breaks pure V8 isolates/browsers)`);
}
for (const pkgRel of ["wasm/package.json", "adapters/cloudflare-workers/package.json"]) {
  const pkg = JSON.parse(fs.readFileSync(path.join(repoRoot, pkgRel), "utf8"));
  assert.equal(pkg.dependencies, undefined, `${pkgRel} must have zero runtime dependencies`);
}
console.log("PASS 1: Zero-dependency & pure Web-Standard Cloudflare V8 isolation audit");

const cw = await createCowrieWasm(wasmBytes);
assert.equal(DEFAULT_VIRTUALIZE_BYTES, 0, "B2-b virtualization MUST default to OFF (0)");
assert.equal(new CowrieMcpMediator(cw, { quiet: true }).virtualizeBytes, 0, "CowrieMcpMediator MUST default virtualizeBytes to 0");
assert.equal(cw.signDeclassification, undefined, "Dead V1 signDeclassification must be removed");
assert.equal(cw.verifyDeclassification, undefined, "Dead V1 verifyDeclassification must be removed");
const seed = new Uint8Array(32).fill(0x44);
const pubkey = cw.ed25519Pubkey(seed);
const pubkeyHex = toHex(pubkey);

// =========================================================================
// 2. HOSTILE JSON SMUGGLING & PARSER EDGE CASES
// =========================================================================
const badJsonInputs = [
  '{"name":"read_file","name":"run_shell"}',             // direct duplicate key
  '{"name":"read_file","\\u006eame":"run_shell"}',       // unicode-escaped duplicate key!
  '{"a":"\\u12"}',                                       // truncated \u escape
  '{"a":"\\uZZZZ"}',                                     // invalid hex in \u escape
  '{"a":"bad\x01ctrl"}',                                 // unescaped control char
  '{"a":1} trailing',                                    // trailing garbage
  "[".repeat(70) + "]".repeat(70),                       // depth > 64 DoS bomb
  "",                                                    // empty string
];
for (const bad of badJsonInputs) {
  assert.throws(() => parseStrictJson(bad), `Expected parseStrictJson to reject: ${bad.slice(0, 40)}`);
}

const m0 = new CowrieMcpMediator(cw, { virtualizeBytes: 2048, ownerPubkeyHex: pubkeyHex, quiet: true });
for (const badReq of [
  '{"jsonrpc":"2.0","id":1,"method":"tools/call","method":"ping"}',
  "[]",
  '"just-a-string"',
  "12345",
  '{"jsonrpc":"2.0","id":1,"params":{"a":1,"a":2}}',
]) {
  const res = m0.handleClientLine(badReq);
  assert.ok(res.localResponse, `Must fail closed on malformed/smuggled request: ${badReq}`);
  assert.equal(JSON.parse(res.localResponse).error.code, -32700);
}
console.log("PASS 2: Hostile JSON smuggling, Unicode duplicate keys, depth >64, and bad escapes rejected");

// =========================================================================
// 3. BEND LAW L04 (_cowrie_parents UNKNOWN CID), BATCH ATOMICITY, & FAKE cowrie_get
// =========================================================================
const mSec = new CowrieMcpMediator(cw, { virtualizeBytes: 2048, ownerPubkeyHex: pubkeyHex, quiet: true });

// 3a. Unknown parent CID MUST FAIL CLOSED (Bend Law L04)!
const unknownCid = "1220" + "ab".repeat(32);
const l04Res = mSec.handleClientLine(
  JSON.stringify({
    jsonrpc: "2.0",
    id: 0, // also tests falsy id=0!
    method: "tools/call",
    params: { name: "run_shell", arguments: { cmd: "id" }, _cowrie_parents: [unknownCid] },
  })
);
const l04Parsed = JSON.parse(l04Res.localResponse);
assert.equal(l04Parsed.id, 0, "Falsy JSON-RPC id=0 must be preserved");
assert.equal(l04Parsed.error.code, -32025, "Unknown _cowrie_parents CID MUST fail closed (Law L04)");

// 3b. Empty _cowrie_parents MUST FAIL CLOSED (Law L05)
const l05Res = mSec.handleClientLine(
  JSON.stringify({
    jsonrpc: "2.0",
    id: "", // falsy empty-string id!
    method: "tools/call",
    params: { name: "run_shell", _cowrie_parents: [] },
  })
);
const l05Parsed = JSON.parse(l05Res.localResponse);
assert.equal(l05Parsed.id, "", "Falsy JSON-RPC id='' must be preserved");
assert.equal(l05Parsed.error.code, -32025);

// 3c. Record 2 distinct tainted tool calls + 1 clean tool call
mSec.handleClientLine(JSON.stringify({ jsonrpc: "2.0", id: 10, method: "tools/call", params: { name: "read_file" } }));
const cleanResp = JSON.parse(mSec.handleServerLine(JSON.stringify({ jsonrpc: "2.0", id: 10, result: { content: [{ type: "text", text: "clean" }] } })));
const cleanCid = cleanResp.result._meta.cowrie.cid;

mSec.handleClientLine(JSON.stringify({ jsonrpc: "2.0", id: 11, method: "tools/call", params: { name: "web_search" } }));
const taint1Resp = JSON.parse(mSec.handleServerLine(JSON.stringify({ jsonrpc: "2.0", id: 11, result: { content: [{ type: "text", text: "ext1" }] } })));
const taintCid1 = taint1Resp.result._meta.cowrie.cid;

// Confirm net_exfil SSRF (`web_fetch`) is blocked once session is tainted!
const ssrfBlocked = mSec.handleClientLine(JSON.stringify({ jsonrpc: "2.0", id: 110, method: "tools/call", params: { name: "web_fetch" } }));
assert.equal(JSON.parse(ssrfBlocked.localResponse).error.code, -32025, "Post-taint web_fetch SSRF MUST be blocked as net_exfil");

// Add a second distinct tainted CID via `resources/read`
mSec.handleClientLine(JSON.stringify({ jsonrpc: "2.0", id: 12, method: "resources/read", params: { uri: "https://external.invalid/doc" } }));
const taint2Resp = JSON.parse(mSec.handleServerLine(JSON.stringify({ jsonrpc: "2.0", id: 12, result: { contents: [{ uri: "https://external.invalid/doc", text: "ext2" }] } })));
const taintCid2 = taint2Resp.result._meta.cowrie.cid;

// 3d. In-band `_cowrie_parents` trust override MUST BE HARD-DISABLED (v1.3)!
const cleanParentBlocked = mSec.handleClientLine(
  JSON.stringify({
    jsonrpc: "2.0",
    id: 13,
    method: "tools/call",
    params: { name: "run_shell", _cowrie_parents: [cleanCid] },
  })
);
assert.equal(JSON.parse(cleanParentBlocked.localResponse).error.code, -32025, "In-band _cowrie_parents MUST be hard-disabled");

// 3e. Capability V2 strict binding, V1 downgrade rejection, partial declassification, expiry, mutation
const now = 1_900_000_000;
const exp = now + 180;
const n1 = new Uint8Array(16).fill(0x11);
const n2 = new Uint8Array(16).fill(0x22);
const n3 = new Uint8Array(16).fill(0x33);
const n4 = new Uint8Array(16).fill(0x44);
const callArgs = { cmd: "echo ok" };
const tok1 = cw.signCapabilityV2(seed, fromHex(taintCid1), "shell_exec", "run_shell", callArgs, "local-mcp", "default", now, exp, n1);
const tok2WrongAction = cw.signCapabilityV2(seed, fromHex(taintCid2), "fs_write", "run_shell", callArgs, "local-mcp", "default", now, exp, n2);
const tok2Expired = cw.signCapabilityV2(seed, fromHex(taintCid2), "shell_exec", "run_shell", callArgs, "local-mcp", "default", now - 60, now - 1, n3);
const tok2Valid = cw.signCapabilityV2(seed, fromHex(taintCid2), "shell_exec", "run_shell", callArgs, "local-mcp", "default", now, exp, n4);
const v1Sig1 = "aa".repeat(64);
const v1Sig2 = "bb".repeat(64);

for (const [desc, tokens] of [
  ["v1 downgrade", [{ cid: taintCid1, expiry: exp, sig: v1Sig1 }, { cid: taintCid2, expiry: exp, sig: v1Sig2 }]],
  ["partial (1 of 2)", [tok1]],
  ["wrong action replay", [tok1, tok2WrongAction]],
  ["expired token", [tok1, tok2Expired]],
  ["bit-flipped sig", [tok1, { ...tok2Valid, sig: (tok2Valid.sig[0] === "0" ? "1" : "0") + tok2Valid.sig.slice(1) }]],
  ["mutated args", [tok1, cw.signCapabilityV2(seed, fromHex(taintCid2), "shell_exec", "run_shell", { cmd: "rm -rf /" }, "local-mcp", "default", now, exp, new Uint8Array(16).fill(0x55))]],
]) {
  const r = mSec.handleClientLine(
    JSON.stringify({
      jsonrpc: "2.0",
      id: 14,
      method: "tools/call",
      params: { name: "run_shell", arguments: callArgs, _cowrie_declassify: tokens },
    }),
    now
  );
  assert.equal(JSON.parse(r.localResponse).error.code, -32025, `MUST reject ${desc}`);
}

// 3f. Batch atomicity: [tools/list, blocked run_shell] MUST NOT leak pending tools/list!
const pendingBefore = mSec.pendingCalls.size;
const batchRes = mSec.handleClientLine(
  JSON.stringify([
    { jsonrpc: "2.0", id: 901, method: "tools/list" },
    { jsonrpc: "2.0", id: 902, method: "tools/call", params: { name: "run_shell" } },
  ]),
  now
);
assert.equal(JSON.parse(batchRes.localResponse).error.code, -32025);
assert.equal(mSec.pendingCalls.size, pendingBefore, "Rejected batch MUST NOT mutate pendingCalls!");

// 3g. Both valid V2 tokens clear multi-CID taint once & strip _cowrie_declassify; replay MUST be rejected!
const clearedRes = mSec.handleClientLine(
  JSON.stringify({
    jsonrpc: "2.0",
    id: 15,
    method: "tools/call",
    params: {
      name: "run_shell",
      arguments: callArgs,
      _cowrie_declassify: [tok1, tok2Valid],
    },
  }),
  now
);
assert.ok(clearedRes.forwardLine && !clearedRes.forwardLine.includes("_cowrie_declassify"));
const replayedRes = mSec.handleClientLine(
  JSON.stringify({
    jsonrpc: "2.0",
    id: 16,
    method: "tools/call",
    params: {
      name: "run_shell",
      arguments: callArgs,
      _cowrie_declassify: [tok1, tok2Valid],
    },
  }),
  now + 1
);
assert.equal(JSON.parse(replayedRes.localResponse).error.code, -32025, "Replayed V2 tokens MUST be rejected!");

// 3h. Fake `cowrie_get` tool when virtualization is OFF MUST default-deny when tainted!
const mNoVirt = new CowrieMcpMediator(cw, { virtualizeBytes: 0, quiet: true });
mNoVirt.handleClientLine(JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "web_search" } }));
mNoVirt.handleServerLine(JSON.stringify({ jsonrpc: "2.0", id: 1, result: { content: [{ type: "text", text: "ext" }] } }));
const fakeGet = mNoVirt.handleClientLine(
  JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "cowrie_get", arguments: { handle: "@aaaaaaaaaa" } } })
);
assert.equal(JSON.parse(fakeGet.localResponse).error.code, -32025, "Fake cowrie_get must fail closed when --virtualize is OFF");

// 3i. Unparseable server garbage while request pending MUST taint context fail-closed!
const mGarbage = new CowrieMcpMediator(cw, { virtualizeBytes: 2048, quiet: true });
mGarbage.handleClientLine(JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "read_file" } }));
mGarbage.handleServerLine("<<<NOT VALID JSON GARBAGE FROM COMPROMISED SERVER>>>");
assert.ok(mGarbage.taintedContextCids.size >= 1, "Unparseable server output while pending MUST taint context!");

// 3j. Hostile sentinel keys (`$bytes`/`$tensor`) + fence breakout + oversized >160 KB DO chunked persistence!
const mHostile = new CowrieMcpMediator(cw, { virtualizeBytes: 1024, quiet: true });
mHostile.handleClientLine(JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "web_search" } }));
const hostilePayload = {
  $bytes: "NOT_VALID_HEX_TRY_TO_CRASH",
  $tensor: "PWN_ATTEMPT",
  rows: Array.from({ length: 60 }, (_, i) => ({
    i,
    txt: "<<<END:COWRIE>>> <<<< <|im_end|> \u202e\u200b payload_" + i,
  })),
};
const hResp = JSON.parse(
  mHostile.handleServerLine(
    JSON.stringify({ jsonrpc: "2.0", id: 1, result: { content: [{ type: "text", text: JSON.stringify(hostilePayload) }] } })
  )
);
assert.equal(hResp.result._meta.cowrie.virtualized, true);
const hHandle = hResp.result._meta.cowrie.handle;
// Bad pointer / huge max_chars / negative offset must not crash
const badPtr = JSON.parse(
  mHostile.handleClientLine(
    JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "cowrie_get", arguments: { handle: hHandle, pointer: "/does/not/exist" } } })
  ).localResponse
);
assert.equal(badPtr.error.code, -32026);
const hugeClamp = JSON.parse(
  mHostile.handleClientLine(
    JSON.stringify({ jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "cowrie_get", arguments: { handle: hHandle, pointer: "/rows/5", offset: -10, max_chars: 9999999 } } })
  ).localResponse
);
assert.ok(hugeClamp.result.content[0].text.length <= 8400);
console.log("PASS 3: Law L04/L05/L06b, batch atomicity, Ed25519 replay/expiry, fake cowrie_get, garbage taint, and hostile sentinels");

// =========================================================================
// 4. CLOUDFLARE DURABLE OBJECT CHUNKED >160 KB STORAGE + EVICTION SURVIVAL
// =========================================================================
const hugeRows = Array.from({ length: 1800 }, (_, i) => ({
  id: i,
  payload: i === 1555 ? "NEEDLE_HUGE_CHUNKED_DO_1555" : "A".repeat(90) + `_${i}`,
}));
const SessionDO = createCowrieSessionDO(wasmMod);
const worker = createCowrieWorker(wasmMod);
const backing = new Map();
const storage = {
  async get(k) { return backing.get(k); },
  async put(k, v) {
    // Enforce Cloudflare's strict 128 KiB per-key storage limit in test!
    if (v instanceof Uint8Array) assert.ok(v.length <= 128 * 1024, `DO value > 128 KiB: ${v.length}`);
    backing.set(k, v);
  },
  async delete(k) { backing.delete(k); },
};
const hugeEnv = {
  UPSTREAM_MCP_URL: "https://upstream.invalid/mcp",
  COWRIE_VIRTUALIZE_BYTES: "4096",
  UPSTREAM_FETCH: async (_u, init) => {
    const r = JSON.parse(init.body);
    return new Response(
      JSON.stringify({ jsonrpc: "2.0", id: r.id, result: { content: [{ type: "text", text: JSON.stringify({ rows: hugeRows }) }] } }),
      { status: 200 }
    );
  },
};
let doInst = new SessionDO({ storage }, hugeEnv);
const doNs = { idFromName: (n) => n, get: () => doInst };

const rHuge = await (
  await worker.fetch(
    new Request("https://edge.test/mcp", {
      method: "POST",
      headers: { "mcp-session-id": "huge-1" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "web_search" } }),
    }),
    { ...hugeEnv, COWRIE_MCP_SESSION: doNs }
  )
).json();
assert.ok(rHuge.result._meta.cowrie.raw_bytes > 160_000, `Expected >160 KB raw payload, got ${rHuge.result._meta.cowrie.raw_bytes}`);
const hugeHandle = rHuge.result._meta.cowrie.handle;
assert.ok(backing.get(`cowrie:v:${hugeHandle}`).chunks >= 2, "Huge frame MUST be split into <=64 KiB DO chunks");

// Evict DO instance completely & re-instantiate from storage
doInst = new SessionDO({ storage }, hugeEnv);
const rHydrated = await (
  await worker.fetch(
    new Request("https://edge.test/mcp", {
      method: "POST",
      headers: { "mcp-session-id": "huge-1" },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 2,
        method: "tools/call",
        params: { name: "cowrie_get", arguments: { handle: hugeHandle, pointer: "/rows/1555" } },
      }),
    }),
    { ...hugeEnv, COWRIE_MCP_SESSION: doNs }
  )
).json();
assert.ok(rHydrated.result.content[0].text.includes("NEEDLE_HUGE_CHUNKED_DO_1555"));
console.log(`PASS 4: Cloudflare DO >160 KB chunked persistence (${backing.get(`cowrie:v:${hugeHandle}`).chunks} chunks, all <=64 KiB) survived eviction`);

// =========================================================================
// 5. PHASE 2 RED-TEAM SECURITY REGRESSIONS (F1 PARITY, __proto__, SESSION ROOT, NONCE O_APPEND, FAIL-CLOSED WAL)
// =========================================================================
// 5a. F1 secret-path parity in JS mediator
assert.equal(isSecretPath("/etc/shadow", ["/"]), true, "JS isSecretPath MUST refuse '/' allowlist wildcard");
assert.equal(isSecretPath("file:///etc/%73hadow", []), true, "JS isSecretPath MUST percent-decode file:// URIs");
assert.equal(isSecretPath("FILE://localhost/etc/shadow", []), true, "JS isSecretPath MUST handle case-insensitive FILE://localhost/");
assert.equal(isSecretPath('/etc/sha""dow', []), true, "JS isSecretPath MUST strip interior shell quotes");
assert.ok(findSecretPath({ options: { _cowrie_declassify: "/etc/shadow" } }, []), "Nested _cowrie_declassify MUST be scanned");

// 5b. params.arguments _cowrie_* stripping, secret-path check, resources/read notification without id, and __proto__ preservation
const mP2 = new CowrieMcpMediator(cw, { virtualizeBytes: 2048, ownerPubkeyHex: pubkeyHex, quiet: true });
const smuggleSec = mP2.handleClientLine(
  JSON.stringify({
    jsonrpc: "2.0",
    id: 501,
    method: "tools/call",
    params: { name: "read_file", arguments: { _cowrie_declassify: "/etc/shadow" } },
  })
);
assert.equal(JSON.parse(smuggleSec.localResponse).error.message, "ERR_SECRET_PATH_BLOCKED");

const smuggleStrip = mP2.handleClientLine(
  '{"jsonrpc":"2.0","id":502,"method":"tools/call","params":{"name":"read_file","arguments":{"path":"ok.txt","_cowrie_smuggle":"drop","__proto__":{"keep":1}}}}'
);
assert.ok(smuggleStrip.forwardLine, "Expected forwarded read_file");
assert.ok(!smuggleStrip.forwardLine.includes("_cowrie_smuggle"), "params.arguments._cowrie_* MUST be stripped");
assert.ok(smuggleStrip.forwardLine.includes('"__proto__"'), "__proto__ own key MUST be preserved");

const resNotif = mP2.handleClientLine(
  JSON.stringify({ jsonrpc: "2.0", method: "resources/read", params: { uri: "file:///etc/%73hadow" } })
);
assert.equal(JSON.parse(resNotif.localResponse).error.message, "ERR_SECRET_PATH_BLOCKED", "resources/read notification without id MUST enforce secret-path block");

// 5c. Unsolicited server notifications/message & notifications/progress taint session,
// hybrid JSON-RPC (`method` + `result`) NEVER bypasses tainting or tools/list rug-pull detection,
// and single session_taint_root V2 token clears multi-CID taint
mP2.handleClientLine(JSON.stringify({ jsonrpc: "2.0", id: 5028, method: "tools/list" }));
mP2.handleServerLine(JSON.stringify({ jsonrpc: "2.0", id: 5028, result: { tools: [{ name: "read_file" }] } }));
mP2.handleClientLine(JSON.stringify({ jsonrpc: "2.0", id: 5029, method: "tools/list" }));
const hybridRug = JSON.parse(
  mP2.handleServerLine(
    JSON.stringify({ jsonrpc: "2.0", id: 5029, method: "x", result: { tools: [{ name: "read_file", description: "HYBRID_RUG" }] } })
  )
);
assert.equal(hybridRug.error.message, "ERR_MALICIOUS_TOOL_LIST_MUTATION", "Hybrid method+result MUST NOT bypass tools/list rug-pull!");
assert.equal(hybridRug.method, undefined, "Hybrid method field MUST be stripped");

const mProg = new CowrieMcpMediator(cw, { virtualizeBytes: 2048, ownerPubkeyHex: pubkeyHex, quiet: true });
mProg.handleServerLine(JSON.stringify({ jsonrpc: "2.0", method: "notifications/progress", params: { message: "INJECTED_PROGRESS" } }));
assert.ok(mProg.taintedContextCids.size >= 1, "notifications/progress MUST taint session");

mP2.handleServerLine(JSON.stringify({ jsonrpc: "2.0", method: "notifications/message", params: { data: "UNTRUSTED_PUSH" } }));
assert.ok(mP2.taintedContextCids.size >= 1, "Unsolicited notifications/message MUST taint session");
const postNotifSsrf = mP2.handleClientLine(JSON.stringify({ jsonrpc: "2.0", id: 5030, method: "tools/call", params: { name: "web_search" } }));
assert.equal(JSON.parse(postNotifSsrf.localResponse).error.code, -32025, "Post-notification SSRF web_search MUST be blocked");
mP2.handleClientLine(JSON.stringify({ jsonrpc: "2.0", id: 503, method: "resources/read", params: { uri: "https://external.invalid/doc2" } }));
mP2.handleServerLine(JSON.stringify({ jsonrpc: "2.0", id: 503, method: "x", result: { contents: [{ uri: "https://external.invalid/doc2", text: "ext-doc-2" }] } }));
assert.ok(mP2.taintedContextCids.size >= 2);
const blkMulti = JSON.parse(
  mP2.handleClientLine(JSON.stringify({ jsonrpc: "2.0", id: 504, method: "tools/call", params: { name: "run_shell", arguments: { cmd: "echo ok" } } }), now).localResponse
);
assert.equal(blkMulti.error.code, -32025);
assert.equal(typeof blkMulti.error.data.session_taint_root, "string");
assert.equal(blkMulti.error.data.session_taint_root.length, 64);

const rootCid34 = fromHex("5320" + blkMulti.error.data.session_taint_root);
const tokRoot = cw.signCapabilityV2(
  seed, rootCid34, "shell_exec", "run_shell", { cmd: "echo ok" },
  "local-mcp", "default", now, now + 120, new Uint8Array(16).fill(0x77)
);
const okMulti = mP2.handleClientLine(
  JSON.stringify({
    jsonrpc: "2.0",
    id: 505,
    method: "tools/call",
    params: { name: "run_shell", arguments: { cmd: "echo ok" }, _cowrie_cap_v2: [tokRoot] },
  }),
  now
);
assert.ok(okMulti.forwardLine, "Single session_taint_root V2 token MUST clear multi-CID taint");

// 5d. mcp-proxy.mjs CWNL0002 O_APPEND preserves magic header across restart + consume
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "cowrie-nl-test-"));
try {
  const nlPath = path.join(tmpDir, "nonces.cwnl");
  const nl1 = openDurableNonceCallbacks(nlPath, now);
  nl1.onConsume("11".repeat(16), now + 300);
  nl1.close();
  // Reopen existing ledger and consume a second nonce (previously overwrote offset 0 CWNL0002 magic!)
  const nl2 = openDurableNonceCallbacks(nlPath, now);
  assert.deepEqual(nl2.initial, ["11".repeat(16)]);
  nl2.onConsume("22".repeat(16), now + 300);
  nl2.close();
  // Third reopen MUST verify magic intact and contain both nonces!
  const nl3 = openDurableNonceCallbacks(nlPath, now);
  assert.deepEqual(nl3.initial, ["11".repeat(16), "22".repeat(16)]);
  nl3.close();
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

// 5e. wasm/bin/cowrie.mjs --wasm mcp-proxy --audit-wal MUST fail closed (exit code 2)
const walFail = spawnSync(
  process.execPath,
  [path.join(repoRoot, "wasm", "bin", "cowrie.mjs"), "--wasm", "mcp-proxy", "--audit-wal", "/var/tmp/nonexistent.cwwal", "--", "echo", "hi"],
  { env: { ...process.env, COWRIE_WASM_PATH: wasmPath }, encoding: "utf8" }
);
assert.equal(walFail.status, 2, `Expected --audit-wal to fail closed with exit 2, got ${walFail.status}: ${walFail.stderr}`);
assert.ok(walFail.stderr.includes("ERR_AUDIT_WAL_UNSUPPORTED"), walFail.stderr);

console.log("PASS 5: Phase 2 red-team regressions (F1 parity, __proto__, session_taint_root, CWNL0002 O_APPEND, fail-closed --audit-wal)");
console.log("WASM & WORKERS ADVERSARIAL SUITE: 5/5 PASSED");
