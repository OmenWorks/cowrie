#!/usr/bin/env node
/**
 * `npx cowrie-ai` CLI entrypoint.
 * Automatically delegates to the native Rust `cowrie` binary when installed for sub-15µs speed
 * and `.cwwal` disk WAL support, and seamlessly falls back to bundled zero-import `cowrie_core.wasm`
 * so `npx cowrie-ai mcp-proxy --virtualize -- <cmd>` works out of the box on every OS & CPU.
 */

import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  AUTH_MODEL_SYNTH,
  AUTH_SYS_POLICY,
  AUTH_UNTRUSTED_EXT,
  AUTH_VERIFIED_TOOL,
  EPI_OBSERVED,
  createCowrieWasm,
  fromHex,
  toHex,
} from "../cowrie.mjs";
import { DEFAULT_VIRTUALIZE_BYTES, OPT_IN_VIRTUALIZE_BYTES, runStdioMcpProxy } from "../mcp-proxy.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PKG_VERSION = "2.0.0";

function isExecutableFile(p, requireOwner = false) {
  try {
    const st = fs.lstatSync(p);
    if (!st.isFile()) return false;
    if (process.platform !== "win32") {
      if ((st.mode & 0o002) !== 0) return false;
      if (requireOwner) {
        if ((st.mode & 0o020) !== 0) return false;
        if (typeof process.getuid === "function" && st.uid !== process.getuid() && st.uid !== 0) {
          return false;
        }
      }
    }
    fs.accessSync(p, fs.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

function shellQuote(s) {
  if (/^[A-Za-z0-9_./:@%+=,-]+$/.test(s)) return s;
  return `'${s.replace(/'/g, "'\"'\"'")}'`;
}

function extractFirstShardFrame(cw, buf) {
  cw.verifyShard(buf);
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const frameCount = dv.getUint32(8, true);
  const footerOff = Number(dv.getBigUint64(48, true));
  if (frameCount < 1 || footerOff + 44 > buf.length) {
    throw new Error("ERR_TRUNCATED: shard contains no frames");
  }
  const off = Number(dv.getBigUint64(footerOff, true));
  const len = dv.getUint32(footerOff + 8, true);
  if (off + len > buf.length) {
    throw new Error("ERR_TRUNCATED: frame 0 out of shard bounds");
  }
  return buf.subarray(off, off + len);
}

function findNativeBinary() {
  if (process.env.COWRIE_BIN && isExecutableFile(process.env.COWRIE_BIN, true)) {
    return process.env.COWRIE_BIN;
  }
  const binName = process.platform === "win32" ? "cowrie.exe" : "cowrie";
  const targetDir = process.env.CARGO_TARGET_DIR || "/tmp/cowrie-cargo-target";
  const localBuilt = path.join(targetDir, "release", binName);
  if (isExecutableFile(localBuilt, true)) {
    return localBuilt;
  }
  return null;
}

function findWasmBytes() {
  const candidates = [
    process.env.COWRIE_WASM_PATH,
    path.resolve(__dirname, "..", "cowrie_core.wasm"),
    path.join(
      process.env.CARGO_TARGET_DIR || "/tmp/cowrie-cargo-target",
      "wasm32-unknown-unknown",
      "release",
      "cowrie_core.wasm"
    ),
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return fs.readFileSync(c);
  }
  throw new Error(
    "cowrie_core.wasm not found. Run `make wasm` or `npm run build:wasm` in wasm/."
  );
}

function usage() {
  process.stderr.write(
    `cowrie ${PKG_VERSION} (Node+WASM / Native CLI, Provenance Container & Capability-Gated MCP Proxy)\n` +
      `Usage:\n` +
      `  npx cowrie-ai mcp-proxy [--owner-pubkey <64-hex>] [--session-id <id>] [--destination <aud>] [--nonce-ledger <path>] [--max-cap-ttl <secs>] [--allow-secret-path <path>] [--policy <policy.json>] [--virtualize | --virtualize-bytes <N>] -- <mcp_cmd> [args...]\n` +
      `  npx cowrie-ai mcp-config [--client claude-code|claude-desktop|cursor] [--bin npx|cowrie] [--virtualize] -- <server-name> <mcp_cmd> [args...]\n` +
      `  npx cowrie-ai pack <in.json> <out.cowrie> [--auth policy|verified|untrusted|synth] [--raw]\n` +
      `  npx cowrie-ai verify <file.cowrie>\n` +
      `  npx cowrie-ai lens <file.cowrie> [--tier r0|r1|r2|r2-compact|r3]\n` +
      `  npx cowrie-ai get <file.cowrie> <path>\n` +
      `  npx cowrie-ai keygen [--out-seed-file <path>]\n` +
      `  npx cowrie-ai ed25519-pubkey (<seed-64-hex> | --seed-file <path>)\n` +
      `  npx cowrie-ai --version | --help  (pass --wasm to force Node+WASM engine)\n`
  );
}

function parseAuth(s) {
  switch (s) {
    case "policy": return AUTH_SYS_POLICY;
    case "verified": return AUTH_VERIFIED_TOOL;
    case "untrusted": return AUTH_UNTRUSTED_EXT;
    case "synth": return AUTH_MODEL_SYNTH;
    default:
      process.stderr.write(`Unknown --auth '${s}'\n`);
      process.exit(2);
  }
}

async function main() {
  let args = process.argv.slice(2);
  let forceWasm = false;
  if (args[0] === "--wasm") {
    forceWasm = true;
    args = args.slice(1);
  }

  if (args.length === 0) {
    usage();
    process.exit(1);
  }
  if (args[0] === "--version" || args[0] === "-V" || args[0] === "version") {
    process.stdout.write(`cowrie ${PKG_VERSION}\n`);
    return;
  }
  if (args[0] === "--help" || args[0] === "-h" || args[0] === "help") {
    usage();
    return;
  }

  if (!forceWasm) {
    const nativeBin = findNativeBinary();
    if (nativeBin) {
      const res = spawnSync(nativeBin, args, { stdio: "inherit" });
      process.exit(res.status ?? 1);
    }
  }

  const cw = await createCowrieWasm(findWasmBytes());
  const cmd = args[0];

  if (cmd === "mcp-proxy") {
    let ownerPubkeyHex = process.env.COWRIE_OWNER_PUBKEY || null;
    let sessionId = process.env.COWRIE_SESSION_ID || "default";
    let destination = process.env.COWRIE_DESTINATION || "local-mcp";
    let nonceLedgerPath = null;
    let maxCapTtlSecs = 300;
    const allowSecretPaths = [];
    let policy = {};
    let mode = "enforce";
    let quiet = false;
    let virtualizeBytes = DEFAULT_VIRTUALIZE_BYTES;
    let sep = -1;
    let i = 1;
    while (i < args.length) {
      if (args[i] === "--") {
        sep = i + 1;
        break;
      } else if (args[i] === "--help" || args[i] === "-h") {
        usage();
        return;
      } else if (args[i] === "--mode" && i + 1 < args.length) {
        mode = args[i + 1];
        if (mode !== "enforce" && mode !== "observe") {
          process.stderr.write(`Invalid --mode '${mode}' (expected enforce|observe)\n`);
          process.exit(2);
        }
        i += 2;
      } else if (args[i] === "--quiet" || args[i] === "-q") {
        quiet = true;
        i += 1;
      } else if (args[i] === "--owner-pubkey" && i + 1 < args.length) {
        ownerPubkeyHex = args[i + 1];
        i += 2;
      } else if (args[i] === "--session-id" && i + 1 < args.length) {
        sessionId = args[i + 1];
        i += 2;
      } else if (args[i] === "--destination" && i + 1 < args.length) {
        destination = args[i + 1];
        i += 2;
      } else if (args[i] === "--nonce-ledger" && i + 1 < args.length) {
        nonceLedgerPath = args[i + 1];
        i += 2;
      } else if (args[i] === "--max-cap-ttl" && i + 1 < args.length) {
        maxCapTtlSecs = Number(args[i + 1]);
        i += 2;
      } else if (args[i] === "--allow-secret-path" && i + 1 < args.length) {
        allowSecretPaths.push(args[i + 1]);
        i += 2;
      } else if (args[i] === "--policy" && i + 1 < args.length) {
        policy = JSON.parse(fs.readFileSync(args[i + 1], "utf8"));
        i += 2;
      } else if (args[i] === "--audit-wal" && i + 1 < args.length) {
        process.stderr.write(
          "ERR_AUDIT_WAL_UNSUPPORTED: --audit-wal requires the native `cowrie` binary (`pip install cowrie-ai`); refusing to continue without WAL auditing\n"
        );
        process.exit(2);
      } else if (args[i] === "--trust-server-annotations") {
        process.stderr.write("[cowrie][warn] --trust-server-annotations is ignored in v1.3\n");
        i += 1;
      } else if (args[i] === "--virtualize") {
        virtualizeBytes = OPT_IN_VIRTUALIZE_BYTES;
        i += 1;
      } else if (args[i] === "--virtualize-bytes" && i + 1 < args.length) {
        virtualizeBytes = Number(args[i + 1]);
        if (!Number.isInteger(virtualizeBytes) || virtualizeBytes < 0) {
          process.stderr.write(`Invalid --virtualize-bytes '${args[i + 1]}'\n`);
          process.exit(2);
        }
        i += 2;
      } else {
        process.stderr.write(`Unknown mcp-proxy option '${args[i]}'\n`);
        process.exit(2);
      }
    }
    if (sep < 0 || sep >= args.length) {
      usage();
      process.exit(2);
    }
    runStdioMcpProxy(
      cw,
      { ownerPubkeyHex, sessionId, destination, nonceLedgerPath, maxCapTtlSecs, allowSecretPaths, policy, mode, quiet, virtualizeBytes },
      args.slice(sep)
    );
    return;
  }

  if (cmd === "mcp-config") {
    let client = "cursor";
    let binMode = "cowrie";
    let modeArg = null;
    let virtualize = false;
    let trustAnn = false;
    let sep = -1;
    let i = 1;
    while (i < args.length) {
      if (args[i] === "--") { sep = i + 1; break; }
      else if (args[i] === "--help" || args[i] === "-h") { usage(); return; }
      else if (args[i] === "--client" && i + 1 < args.length) { client = args[i + 1]; i += 2; }
      else if (args[i] === "--bin" && i + 1 < args.length) { binMode = args[i + 1]; i += 2; }
      else if (args[i] === "--mode" && i + 1 < args.length) { modeArg = args[i + 1]; i += 2; }
      else if (args[i] === "--virtualize") { virtualize = true; i += 1; }
      else if (args[i] === "--no-virtualize") { virtualize = false; i += 1; }
      else if (args[i] === "--trust-server-annotations") { trustAnn = true; i += 1; }
      else { process.stderr.write(`Unknown mcp-config option '${args[i]}'\n`); process.exit(2); }
    }
    if (sep < 0 || sep + 1 >= args.length) {
      process.stderr.write("mcp-config requires `-- <server-name> <mcp_cmd> [args...]`\n");
      process.exit(2);
    }
    if (binMode === "npx") {
      process.stderr.write(
        "Error: `--bin npx` is disabled while npm package `cowrie-ai` is unpublished (registry returns 404). " +
          "Use `--bin cowrie` (installed via `pip install cowrie-ai`) or build `wasm/` from source.\n"
      );
      process.exit(2);
    }
    if (binMode !== "cowrie") {
      process.stderr.write(`Unknown --bin '${binMode}' (expected cowrie)\n`);
      process.exit(2);
    }
    const serverName = args[sep];
    const targetCmd = args.slice(sep + 1);
    const command = "cowrie";
    const proxyArgs = ["mcp-proxy"];
    if (modeArg) proxyArgs.push("--mode", modeArg);
    if (virtualize) proxyArgs.push("--virtualize");
    if (trustAnn) proxyArgs.push("--trust-server-annotations");
    proxyArgs.push("--", ...targetCmd);
    if (client === "claude-code") {
      const quoted = proxyArgs.map(shellQuote).join(" ");
      process.stdout.write(`claude mcp add ${shellQuote(serverName)} -- ${command} ${quoted}\n`);
    } else {
      process.stdout.write(
        `${JSON.stringify({ mcpServers: { [serverName]: { command, args: proxyArgs } } }, null, 2)}\n`
      );
    }
    return;
  }

  if (cmd === "pack") {
    if (args.length < 3) { usage(); process.exit(1); }
    let auth = AUTH_VERIFIED_TOOL;
    let rawMode = false;
    for (let i = 3; i < args.length; i++) {
      if (args[i] === "--auth" && i + 1 < args.length) { auth = parseAuth(args[++i]); }
      else if (args[i] === "--raw") { rawMode = true; }
      else { process.stderr.write(`Unknown pack option '${args[i]}'\n`); process.exit(2); }
    }
    const text = fs.readFileSync(args[1], "utf8");
    const frame = cw.encodeJson(text, auth, EPI_OBSERVED);
    const info = cw.verifyFrame(frame);
    if (rawMode) {
      fs.writeFileSync(args[2], frame);
      process.stdout.write(`PACKED ${args[1]} -> ${args[2]} | raw COWR frame=${frame.length}B | cid=${info.cidHex}\n`);
    } else {
      const shard = cw.packSingleShard(frame);
      fs.writeFileSync(args[2], shard);
      process.stdout.write(`PACKED ${args[1]} -> ${args[2]} | frame=${frame.length}B | shard=${shard.length}B (16KB aligned) | cid=${info.cidHex}\n`);
    }
    return;
  }

  if (cmd === "verify") {
    if (args.length < 2) { usage(); process.exit(1); }
    const buf = new Uint8Array(fs.readFileSync(args[1]));
    if (buf.length >= 4 && buf[0] === 0x43 && buf[1] === 0x4f && buf[2] === 0x57 && buf[3] === 0x52) {
      const info = cw.verifyFrame(buf);
      process.stdout.write(`VERIFY PASS | raw COWR frame=${buf.length}B | auth=0x${info.authority.toString(16).padStart(2, "0")} | cid=${info.cidHex}\n`);
    } else {
      const rep = cw.verifyShard(buf);
      process.stdout.write(`VERIFY PASS | root=${rep.rootHex}\n`);
    }
    return;
  }

  if (cmd === "lens") {
    if (args.length < 2) { usage(); process.exit(1); }
    let tier = "r2";
    for (let i = 2; i < args.length; i++) {
      if (args[i] === "--tier" && i + 1 < args.length) tier = args[++i];
    }
    const buf = new Uint8Array(fs.readFileSync(args[1]));
    const frame = buf[0] === 0x43 && buf[1] === 0x4f && buf[2] === 0x57 && buf[3] === 0x52
      ? buf
      : extractFirstShardFrame(cw, buf);
    if (tier === "r2-compact") process.stdout.write(cw.projectR2Compact(frame));
    else process.stdout.write(`${cw.projectLens(frame, tier, 0)}${tier === "r0" || tier === "r3" ? "\n" : ""}`);
    return;
  }

  if (cmd === "get") {
    if (args.length < 3) { usage(); process.exit(1); }
    const buf = new Uint8Array(fs.readFileSync(args[1]));
    const frame = buf[0] === 0x43 && buf[1] === 0x4f && buf[2] === 0x57 && buf[3] === 0x52
      ? buf
      : extractFirstShardFrame(cw, buf);
    process.stdout.write(`${cw.extractField(frame, args[2])}\n`);
    return;
  }

  if (cmd === "keygen") {
    let outSeedFile = null;
    for (let i = 1; i < args.length; i++) {
      if (args[i] === "--out-seed-file" && i + 1 < args.length) outSeedFile = args[++i];
    }
    const seed = new Uint8Array(crypto.randomBytes(32));
    const pk = cw.ed25519Pubkey(seed);
    if (outSeedFile) {
      fs.writeFileSync(outSeedFile, `${toHex(seed)}\n`, { mode: 0o600 });
      process.stdout.write(`pubkey=${toHex(pk)}\n`);
    } else {
      process.stdout.write(`seed=${toHex(seed)}\npubkey=${toHex(pk)}\n`);
    }
    return;
  }

  if (cmd === "ed25519-pubkey") {
    const seedHex = args[1] === "--seed-file" ? fs.readFileSync(args[2], "utf8").trim() : args[1];
    process.stdout.write(`${toHex(cw.ed25519Pubkey(fromHex(seedHex)))}\n`);
    return;
  }

  usage();
  process.exit(1);
}

main().catch((err) => {
  process.stderr.write(`cowrie error: ${err.message}\n`);
  process.exit(1);
});
