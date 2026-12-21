/**
 * Node.js stdio runner wrapping `CowrieMcpMediator` (`mcp-mediator.mjs`).
 * Re-exports all mediator helpers so existing Node imports keep working unchanged.
 */

import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import {
  CowrieMcpMediator,
  DEFAULT_VIRTUALIZE_BYTES,
  MAX_VIRTUAL_ENTRIES,
  OPT_IN_VIRTUALIZE_BYTES,
  classifyMcpTool,
  findSecretPath,
  isSecretPath,
  isUntrustedSourceTool,
  normalizeRpcId,
  parseStrictJson,
} from "./mcp-mediator.mjs";

export {
  CowrieMcpMediator,
  DEFAULT_VIRTUALIZE_BYTES,
  MAX_VIRTUAL_ENTRIES,
  OPT_IN_VIRTUALIZE_BYTES,
  classifyMcpTool,
  findSecretPath,
  isSecretPath,
  isUntrustedSourceTool,
  normalizeRpcId,
  parseStrictJson,
};

const NONCE_MAGIC = Buffer.from("CWNL0002", "ascii");
const DEFAULT_MAX_MCP_LINE_BYTES = 16 * 1024 * 1024;
const MAX_ALLOWED_MCP_LINE_BYTES = 64 * 1024 * 1024;

export function openDurableNonceCallbacks(nonceLedgerPath, nowUnixSecs = Math.floor(Date.now() / 1000)) {
  if (!nonceLedgerPath) return { initial: [], onConsume: null, close: () => {} };
  fs.mkdirSync(path.dirname(nonceLedgerPath), { recursive: true });
  const flags =
    fs.constants.O_RDWR |
    fs.constants.O_CREAT |
    fs.constants.O_APPEND |
    (fs.constants.O_NOFOLLOW || 0);
  const fd = fs.openSync(nonceLedgerPath, flags, 0o600);
  let st;
  try {
    st = fs.fstatSync(fd);
    if (!st.isFile()) {
      throw new Error(`Nonce ledger is not a regular file: ${nonceLedgerPath}`);
    }
    if (process.platform !== "win32" && (st.mode & 0o077) !== 0) {
      throw new Error(`Nonce ledger permissions too permissive (must be 0600): ${nonceLedgerPath}`);
    }
  } catch (err) {
    fs.closeSync(fd);
    throw err;
  }
  const initial = [];
  if (st.size === 0) {
    fs.writeSync(fd, NONCE_MAGIC);
    fs.fsyncSync(fd);
  } else {
    const raw = Buffer.alloc(st.size);
    fs.readSync(fd, raw, 0, st.size, 0);
    if (raw.length < 8 || !raw.subarray(0, 8).equals(NONCE_MAGIC) || (raw.length - 8) % 24 !== 0) {
      fs.closeSync(fd);
      throw new Error(`Corrupt nonce ledger: ${nonceLedgerPath}`);
    }
    const nowBig = BigInt(nowUnixSecs);
    for (let off = 8; off < raw.length; off += 24) {
      const exp = raw.readBigUInt64LE(off + 16);
      if (exp + 30n >= nowBig) {
        initial.push(raw.subarray(off, off + 16).toString("hex"));
      }
    }
  }
  const onConsume = (nonceHex, expirySecs) => {
    const rec = Buffer.alloc(24);
    Buffer.from(nonceHex, "hex").copy(rec, 0);
    rec.writeBigUInt64LE(BigInt(expirySecs), 16);
    // O_APPEND ensures every record is appended atomically at EOF, never overwriting offset 0 magic.
    fs.writeSync(fd, rec);
    fs.fsyncSync(fd);
  };
  const close = () => {
    try { fs.closeSync(fd); } catch {}
  };
  return { initial, onConsume, close };
}

export function resolveRealpathDeepest(rawPath) {
  let p = String(rawPath || "");
  if (!p) return p;
  const home = os.homedir();
  if (p === "~" || p === "$HOME" || p === "${HOME}") {
    p = home;
  } else if (p.startsWith("~/")) {
    p = path.join(home, p.slice(2));
  } else if (p.startsWith("$HOME/")) {
    p = path.join(home, p.slice(6));
  } else if (p.startsWith("${HOME}/")) {
    p = path.join(home, p.slice(8));
  }
  try {
    return fs.realpathSync(p);
  } catch {
    // Walk components with lstat + readlink so dangling symlinks still resolve to their target!
    const isAbs = path.isAbsolute(p);
    let cur = isAbs ? path.parse(p).root : process.cwd();
    const rest = (isAbs ? p.slice(cur.length) : p).split(/[\\/]+/).filter(Boolean);
    const queue = [...rest];
    let hops = 0;
    while (queue.length > 0) {
      const seg = queue.shift();
      if (!seg || seg === ".") continue;
      if (seg === "..") {
        cur = path.dirname(cur);
        continue;
      }
      const next = path.join(cur, seg);
      try {
        const lst = fs.lstatSync(next);
        if (lst.isSymbolicLink()) {
          hops += 1;
          if (hops > 40) return p;
          const target = fs.readlinkSync(next);
          if (path.isAbsolute(target)) {
            const tRoot = path.parse(target).root;
            cur = tRoot;
            const tParts = target.slice(tRoot.length).split(/[\\/]+/).filter(Boolean);
            queue.unshift(...tParts);
          } else {
            const tParts = target.split(/[\\/]+/).filter(Boolean);
            queue.unshift(...tParts);
          }
          continue;
        }
      } catch {
        // Nonexistent component: keep lexical continuation
      }
      cur = next;
    }
    return cur;
  }
}

function attachBoundedLineReader(stream, maxBytes, onLine, onTooLong, onClose) {
  let chunks = [];
  let bufBytes = 0;
  let discarding = false;
  let droppedBytes = 0;

  const flushLine = (sliceBuf) => {
    let end = sliceBuf.length;
    if (end > 0 && sliceBuf[end - 1] === 0x0d) end -= 1;
    const line = sliceBuf.subarray(0, end).toString("utf8");
    onLine(line);
  };

  stream.on("data", (chunk) => {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    let start = 0;
    while (start < buf.length) {
      const nl = buf.indexOf(0x0a, start);
      if (discarding) {
        if (nl < 0) {
          droppedBytes += buf.length - start;
          return;
        }
        droppedBytes += nl - start + 1;
        const totalDropped = droppedBytes;
        discarding = false;
        droppedBytes = 0;
        onTooLong(totalDropped);
        start = nl + 1;
        continue;
      }
      if (nl < 0) {
        const rem = buf.length - start;
        if (bufBytes + rem > maxBytes) {
          droppedBytes = bufBytes + rem;
          chunks = [];
          bufBytes = 0;
          discarding = true;
        } else {
          chunks.push(start === 0 ? buf : buf.subarray(start));
          bufBytes += rem;
        }
        return;
      }
      const partLen = nl - start;
      if (bufBytes + partLen > maxBytes) {
        const totalDropped = bufBytes + partLen + 1;
        chunks = [];
        bufBytes = 0;
        onTooLong(totalDropped);
      } else {
        chunks.push(buf.subarray(start, nl));
        const full = chunks.length === 1 ? chunks[0] : Buffer.concat(chunks, bufBytes + partLen);
        chunks = [];
        bufBytes = 0;
        flushLine(full);
      }
      start = nl + 1;
    }
  });

  stream.on("end", () => {
    if (discarding) {
      const totalDropped = droppedBytes;
      discarding = false;
      droppedBytes = 0;
      onTooLong(totalDropped);
    } else if (bufBytes > 0) {
      const full = chunks.length === 1 ? chunks[0] : Buffer.concat(chunks, bufBytes);
      chunks = [];
      bufBytes = 0;
      flushLine(full);
    }
    if (onClose) onClose();
  });
}

export function runStdioMcpProxy(cw, options, cmdArgs) {
  if (!cmdArgs || cmdArgs.length === 0) {
    process.stderr.write("mcp-proxy requires `-- <mcp_cmd> [args...]`\n");
    process.exit(2);
  }
  const envMax = Number(process.env.COWRIE_MAX_MCP_LINE_BYTES);
  const maxLineBytes =
    Number.isFinite(envMax) && envMax > 0
      ? Math.max(4096, Math.min(Math.floor(envMax), MAX_ALLOWED_MCP_LINE_BYTES))
      : DEFAULT_MAX_MCP_LINE_BYTES;

  const { initial, onConsume, close: closeNonce } = openDurableNonceCallbacks(options?.nonceLedgerPath);
  const mediator = new CowrieMcpMediator(cw, {
    ...options,
    resolveRealpath: resolveRealpathDeepest,
    onNonceConsume: onConsume,
  });
  for (const nh of initial) mediator.spentNonces.add(nh);
  const child = spawn(cmdArgs[0], cmdArgs.slice(1), {
    stdio: ["pipe", "pipe", "inherit"],
  });
  child.on("error", (err) => {
    closeNonce();
    process.stderr.write(`Failed to spawn MCP server '${cmdArgs[0]}': ${err.message}\n`);
    process.exit(1);
  });

  attachBoundedLineReader(
    child.stdout,
    maxLineBytes,
    (line) => {
      if (!line.trim()) return;
      const out = mediator.handleServerLine(line);
      process.stdout.write(`${out}\n`);
    },
    (dropped) => {
      mediator.recordOversizedServerLine(dropped);
      const msg = JSON.stringify({
        jsonrpc: "2.0",
        id: null,
        error: {
          code: -32026,
          message: `ERR_ALLOC_LIMIT: MCP server response line exceeds ${maxLineBytes} byte limit`,
        },
      });
      process.stdout.write(`${msg}\n`);
    },
    null
  );

  attachBoundedLineReader(
    process.stdin,
    maxLineBytes,
    (line) => {
      if (!line.trim()) return;
      const res = mediator.handleClientLine(line);
      if (res.localResponse) {
        process.stdout.write(`${res.localResponse}\n`);
      } else if (res.forwardLine) {
        child.stdin.write(`${res.forwardLine}\n`);
      }
    },
    () => {
      const msg = JSON.stringify({
        jsonrpc: "2.0",
        id: null,
        error: {
          code: -32700,
          message: `ERR_ALLOC_LIMIT: JSON-RPC request line exceeds ${maxLineBytes} byte limit`,
        },
      });
      process.stdout.write(`${msg}\n`);
    },
    () => {
      child.stdin.end();
    }
  );

  child.on("exit", (code) => {
    closeNonce();
    process.exit(code ?? 0);
  });
}
