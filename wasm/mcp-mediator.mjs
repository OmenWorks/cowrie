/**
 * Zero-dependency, pure Web-Standard (browser / Cloudflare Workers / Deno / Node) Cowrie MCP
 * protocol mediator backed by `cowrie_core.wasm`.
 *
 * Strictly NO `node:*` imports and NO Node `Buffer` globals so it runs natively inside
 * Cloudflare Workers V8 Isolates (zero `nodejs_compat` required) and browsers.
 */

import {
  AUTH_UNTRUSTED_EXT,
  AUTH_VERIFIED_TOOL,
  EPI_OBSERVED,
  fromHex,
  toHex,
} from "./cowrie.mjs";

// B2-b virtualization is OFF by default; opt-in >= 65536 for large logs / Minsky Spill Arena.
export const DEFAULT_VIRTUALIZE_BYTES = 0;
export const OPT_IN_VIRTUALIZE_BYTES = 65536;
export const MAX_VIRTUAL_ENTRIES = 512;
export const DEFAULT_MAX_CAP_TTL_SECS = 300;

const _enc = new TextEncoder();
const _decUtf8Strict = new TextDecoder("utf-8", { fatal: true });
const utf8ByteLength = (s) => _enc.encode(s).length;

const SECRET_SEGMENTS = new Set([
  ".ssh", ".aws", ".kube", ".gnupg", ".config-secrets", ".secrets", ".docker",
  "shadow", "gshadow", "master.passwd", "sudoers", "sudoers.d", ".netrc", ".npmrc", ".pypirc",
  ".git-credentials", ".pgpass", ".my.cnf", "credentials", "credentials.json",
  "application_default_credentials.json", "id_rsa", "id_rsa.pub", "id_ed25519",
  "id_ecdsa", "id_dsa", "authorized_keys", "known_hosts", "master.key",
  "secrets.yaml", "secrets.yml", "secrets.json", "token.json",
]);
const SECRET_EXTS = [".pem", ".key", ".p12", ".pfx", ".kdbx"];
const COWRIE_CONTROL_KEYS = new Set(["_cowrie_cap_v2", "_cowrie_declassify", "_cowrie_parents"]);

function setOwnProp(obj, k, v) {
  Object.defineProperty(obj, k, {
    value: v,
    enumerable: true,
    writable: true,
    configurable: true,
  });
}

function percentDecodeUri(s) {
  const bytes = [];
  for (let i = 0; i < s.length; i++) {
    if (s[i] === "%" && i + 2 < s.length && isHexDigit(s[i + 1]) && isHexDigit(s[i + 2])) {
      bytes.push(parseInt(s.slice(i + 1, i + 3), 16));
      i += 2;
      continue;
    }
    const chBytes = _enc.encode(s[i]);
    for (let j = 0; j < chBytes.length; j++) bytes.push(chBytes[j]);
  }
  try {
    return _decUtf8Strict.decode(new Uint8Array(bytes));
  } catch {
    return s;
  }
}

function stripFileUri(s) {
  if (s.length >= 7 && s.slice(0, 7).toLowerCase() === "file://") {
    let rest = s.slice(7);
    const qpos = rest.search(/[?#]/);
    if (qpos >= 0) rest = rest.slice(0, qpos);
    if (rest.length >= 10 && rest.slice(0, 10).toLowerCase() === "localhost/") {
      rest = rest.slice(9); // keep leading '/'
    } else if (rest.startsWith("127.0.0.1/")) {
      return [percentDecodeUri(`/${rest.slice(10)}`), true];
    }
    return [percentDecodeUri(rest), true];
  }
  return [s, false];
}

function stripShellQuotes(s) {
  return s.replace(/["'`]/g, "");
}

function unescapePosixBackslashes(s) {
  let out = "";
  for (let i = 0; i < s.length; i++) {
    if (s[i] === "\\") {
      if (i + 1 < s.length) out += s[++i];
    } else {
      out += s[i];
    }
  }
  return out;
}

function lexicalNormalizePath(s) {
  const isAbs = s.startsWith("/");
  const parts = [];
  for (const seg of s.split("/")) {
    if (seg === "" || seg === ".") continue;
    if (seg === "..") {
      if (parts.length > 0 && parts[parts.length - 1] !== "..") parts.pop();
      else if (!isAbs) parts.push("..");
    } else {
      parts.push(seg);
    }
  }
  return isAbs ? `/${parts.join("/")}` : parts.join("/");
}

function pathLooksSecret(p) {
  const norm = String(p || "").replace(/\\/g, "/").toLowerCase();
  const segs = norm.split("/").filter(Boolean);
  if (segs.length === 0) return false;
  for (const seg of segs) {
    if (SECRET_SEGMENTS.has(seg) || seg === ".env" || seg.startsWith(".env.")) return true;
    if (SECRET_EXTS.some((ext) => seg.endsWith(ext))) return true;
  }
  const procIdx = segs.indexOf("proc");
  if (procIdx >= 0 && segs.length > procIdx + 1) {
    const last = segs[segs.length - 1];
    if (last === "environ" || last === "maps" || last === "mem") return true;
  }
  return false;
}

export function isSecretPath(raw, allowlist = [], resolveRealpath = null) {
  if (typeof raw !== "string") return false;
  const trimmed = raw.trim().replace(/^["'`]+|["'`]+$/g, "");
  if (!trimmed) return false;
  const dequoted = stripShellQuotes(trimmed);
  if (!dequoted) return false;
  const [uriStripped, wasUri] = stripFileUri(dequoted);
  const stripped = wasUri ? uriStripped : uriStripped.startsWith("@") ? uriStripped.slice(1) : uriStripped;
  if (!stripped) return false;

  const probes = [stripped];
  if (stripped.includes("\\")) {
    probes.push(unescapePosixBackslashes(stripped));
  }

  const candidates = [];
  const resolvedProbes = [];
  for (const probe of probes) {
    candidates.push(probe, lexicalNormalizePath(probe));
    let resolved = null;
    if (typeof resolveRealpath === "function") {
      try {
        const real = resolveRealpath(probe);
        if (typeof real === "string" && real.length > 0) {
          candidates.push(real);
          resolved = lexicalNormalizePath(real);
        }
      } catch {
        // Ignore unreachable paths
      }
    }
    resolvedProbes.push(resolved ?? lexicalNormalizePath(probe));
  }

  if (!candidates.some((c) => pathLooksSecret(c))) return false;

  const checkAllow = (cand) => {
    const candNorm = lexicalNormalizePath(cand);
    for (const a of allowlist || []) {
      const aStr = String(a || "").trim();
      if (!aStr) continue;
      let aCanon = lexicalNormalizePath(aStr);
      if (typeof resolveRealpath === "function") {
        try {
          const r = resolveRealpath(aStr);
          if (typeof r === "string" && r.length > 0) aCanon = lexicalNormalizePath(r);
        } catch {}
      }
      const aTrimmed = aCanon.replace(/\/+$/, "");
      if (!aTrimmed) continue; // Refuse "/" root wildcard in allowlist!
      if (candNorm === aCanon || candNorm.startsWith(`${aTrimmed}/`)) {
        return true;
      }
    }
    return false;
  };

  // Permit ONLY if EVERY resolved canonical probe is explicitly allowlisted.
  return !(resolvedProbes.length > 0 && resolvedProbes.every(checkAllow));
}

export function findSecretPath(val, allowlist = [], resolveRealpath = null, opts = {}) {
  const skipTopControlKeys = opts.skipTopControlKeys !== false;
  if (typeof val === "string") {
    if (isSecretPath(val, allowlist, resolveRealpath)) return val;
    // Scan quoted spans with spaces (e.g. `cat "/tmp/my dir/link"` or `open(".env","r")`)
    for (const delim of ['"', "'"]) {
      const parts = val.split(delim);
      for (let i = 1; i < parts.length; i += 2) {
        if (parts[i] && isSecretPath(parts[i], allowlist, resolveRealpath)) return parts[i];
      }
    }
    for (const tok of val.split(/[\s;|&<>(){},]+/)) {
      if (!tok) continue;
      const cleaned = tok.startsWith("-d@") ? tok.slice(3) : tok.startsWith("@") ? tok.slice(1) : tok;
      if (isSecretPath(cleaned, allowlist, resolveRealpath)) return cleaned;
      const atIdx = cleaned.indexOf("@");
      if (atIdx >= 0) {
        const rhs = cleaned.slice(atIdx + 1);
        if (rhs && isSecretPath(rhs, allowlist, resolveRealpath)) return rhs;
      }
      const eqFirst = cleaned.indexOf("=");
      if (eqFirst >= 0) {
        const rhs = cleaned.slice(eqFirst + 1);
        if (isSecretPath(rhs, allowlist, resolveRealpath)) return rhs;
      }
      const eqLast = cleaned.lastIndexOf("=");
      if (eqLast > eqFirst) {
        const rhs = cleaned.slice(eqLast + 1);
        if (isSecretPath(rhs, allowlist, resolveRealpath)) return rhs;
      }
      if (cleaned.length > 2 && cleaned[0] === "-" && /^[A-Za-z]$/.test(cleaned[1])) {
        const rest = cleaned.slice(2);
        if (isSecretPath(rest, allowlist, resolveRealpath)) return rest;
      }
    }
    return null;
  }
  if (Array.isArray(val)) {
    for (const item of val) {
      const hit = findSecretPath(item, allowlist, resolveRealpath, { skipTopControlKeys: false });
      if (hit) return hit;
    }
    return null;
  }
  if (val && typeof val === "object") {
    for (const [k, v] of Object.entries(val)) {
      if (skipTopControlKeys && COWRIE_CONTROL_KEYS.has(k)) continue;
      const hit = findSecretPath(v, allowlist, resolveRealpath, { skipTopControlKeys: false });
      if (hit) return hit;
    }
  }
  return null;
}

/** Pure Web-Standard `COWRIE_TAINT_SET_V1` session taint root (`0x53 0x20 || SHA-256(...)`). */
function computeSessionTaintRootCid(cw, cidU8List) {
  const uniqueByHex = new Map();
  for (const c of cidU8List) {
    if (c instanceof Uint8Array && c.length === 34) {
      uniqueByHex.set(toHex(c), c);
    }
  }
  const sortedHex = Array.from(uniqueByHex.keys()).sort();
  const parts = [_enc.encode("COWRIE_TAINT_SET_V1\0")];
  for (const h of sortedHex) parts.push(uniqueByHex.get(h));
  const digest = fromHex(cw.sha256Hex(concatU8(...parts)));
  const out = new Uint8Array(34);
  out[0] = 0x53;
  out[1] = 0x20;
  out.set(digest, 2);
  return out;
}

function concatU8(...parts) {
  const total = parts.reduce((acc, p) => acc + p.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

const LOCAL_READONLY_TOOLS = new Set([
  "read_file", "get_file", "list_dir", "list_directory", "list_files", "ls",
  "stat", "grep", "rg", "search_files", "find_files", "inspect", "status",
  "get_status", "ping", "echo", "add", "get_time", "health", "help",
  "describe", "version", "list_tables", "query_readonly",
]);

const RESERVED_SENTINELS = new Set(["$bytes", "$tensor", "$float", "$map"]);

const COWRIE_GET_TOOL_DEF = {
  name: "cowrie_get",
  description:
    "Retrieve an exact RFC 6901 JSON Pointer, line range, or bounded grep slice from a virtualized Cowrie handle (preserving causal taint).",
  annotations: { readOnlyHint: true, destructiveHint: false, openWorldHint: false },
  inputSchema: {
    type: "object",
    required: ["handle"],
    properties: {
      handle: {
        type: "string",
        description: "10-letter Cowrie handle from VIRTUALIZED_TOOL_OUTPUT (e.g. @abcdefghij)",
      },
      pointer: {
        type: "string",
        description: "Optional RFC 6901 JSON Pointer (e.g. /results/3, /output, /text)",
      },
      grep: {
        type: "string",
        description: "Optional substring or bounded wildcard pattern to search inside the target",
      },
      lines: {
        type: "array",
        items: { type: "integer" },
        description: "Optional 1-based inclusive [start, end] line range",
      },
      offset: { type: "integer", description: "Optional char offset for pagination" },
      max_chars: {
        type: "integer",
        description: "Optional max output characters (default 2400, max 8192)",
      },
    },
  },
};

function isHexDigit(ch) {
  return (
    (ch >= "0" && ch <= "9") ||
    (ch >= "a" && ch <= "f") ||
    (ch >= "A" && ch <= "F")
  );
}

/** Fail-closed RFC 8259 JSON parser rejecting duplicate object keys, bad escapes, and >64 depth. */
export function parseStrictJson(text) {
  if (typeof text !== "string") throw new Error("ERR_INVALID_JSON: expected string input");
  let i = 0;
  const n = text.length;
  const skipWs = () => {
    while (i < n && (text[i] === " " || text[i] === "\t" || text[i] === "\r" || text[i] === "\n")) i++;
  };
  const scanString = () => {
    if (text[i] !== '"') throw new Error("ERR_INVALID_JSON: expected string");
    const start = i++;
    while (i < n) {
      const ch = text[i++];
      if (ch === "\\") {
        if (i >= n) throw new Error("ERR_INVALID_JSON: unterminated escape");
        const esc = text[i++];
        if (esc === "u") {
          if (i + 4 > n) throw new Error("ERR_INVALID_JSON: truncated unicode escape");
          for (let h = 0; h < 4; h++) {
            if (!isHexDigit(text[i + h])) throw new Error("ERR_INVALID_JSON: invalid unicode hex");
          }
          i += 4;
        } else if (!'"\\/bfnrt'.includes(esc)) {
          throw new Error("ERR_INVALID_JSON: invalid escape sequence");
        }
      } else if (ch === '"') {
        return JSON.parse(text.slice(start, i));
      } else if (ch.charCodeAt(0) < 0x20) {
        throw new Error("ERR_INVALID_JSON: unescaped control character");
      }
    }
    throw new Error("ERR_INVALID_JSON: unterminated string");
  };
  const scanValue = (depth) => {
    if (depth > 64) throw new Error("ERR_DEPTH_EXCEEDED");
    skipWs();
    if (i >= n) throw new Error("ERR_INVALID_JSON: unexpected EOF");
    const ch = text[i];
    if (ch === "{") {
      i++;
      skipWs();
      const seen = new Set();
      if (text[i] === "}") { i++; return; }
      while (true) {
        skipWs();
        const k = scanString();
        if (seen.has(k)) throw new Error(`ERR_DUPLICATE_KEY: '${k}'`);
        seen.add(k);
        skipWs();
        if (text[i] !== ":") throw new Error("ERR_INVALID_JSON: expected ':'");
        i++;
        scanValue(depth + 1);
        skipWs();
        if (text[i] === ",") { i++; continue; }
        if (text[i] === "}") { i++; return; }
        throw new Error("ERR_INVALID_JSON: expected ',' or '}'");
      }
    } else if (ch === "[") {
      i++;
      skipWs();
      if (text[i] === "]") { i++; return; }
      while (true) {
        scanValue(depth + 1);
        skipWs();
        if (text[i] === ",") { i++; continue; }
        if (text[i] === "]") { i++; return; }
        throw new Error("ERR_INVALID_JSON: expected ',' or ']'");
      }
    } else if (ch === '"') {
      scanString();
    } else if (ch === "t" && text.startsWith("true", i)) {
      i += 4;
    } else if (ch === "f" && text.startsWith("false", i)) {
      i += 5;
    } else if (ch === "n" && text.startsWith("null", i)) {
      i += 4;
    } else {
      const numRe = /-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/y;
      numRe.lastIndex = i;
      const m = numRe.exec(text);
      if (!m) throw new Error("ERR_INVALID_JSON: invalid token");
      i += m[0].length;
    }
  };
  scanValue(0);
  skipWs();
  if (i !== n) throw new Error("ERR_INVALID_JSON: trailing garbage");
  return JSON.parse(text);
}

/** Escape literal untrusted JSON objects containing reserved Cowrie sentinel keys (`$bytes`/`$tensor`/`$float`/`$map`). */
function toCowrieSafeValue(v, depth = 0, escapeSentinels = true) {
  if (depth > 56) {
    return typeof v === "string" ? v : JSON.stringify(v);
  }
  if (v === null || typeof v === "boolean" || typeof v === "string") return v;
  if (typeof v === "number") {
    if (Number.isNaN(v)) return { $float: "NaN" };
    if (v === Infinity) return { $float: "Infinity" };
    if (v === -Infinity) return { $float: "-Infinity" };
    return Object.is(v, -0) ? 0 : v;
  }
  if (Array.isArray(v)) return v.map((item) => toCowrieSafeValue(item, depth + 1, escapeSentinels));
  if (typeof v === "object") {
    const out = {};
    let hasSentinel = false;
    for (const [k, val] of Object.entries(v)) {
      if (RESERVED_SENTINELS.has(k)) hasSentinel = true;
      setOwnProp(out, k, toCowrieSafeValue(val, depth + 1, escapeSentinels));
    }
    return escapeSentinels && hasSentinel ? { $map: out } : out;
  }
  return String(v);
}

export function normalizeRpcId(id) {
  if (id === undefined) return null;
  if (id === null) return "null";
  if (typeof id === "number") return Number.isInteger(id) ? `n:${id}` : `f:${id}`;
  if (typeof id === "string") return `s:${id}`;
  return `o:${JSON.stringify(id)}`;
}

export function classifyMcpTool(toolName, _readonlyHints, policy) {
  if (policy.privilegedOverrides?.has(toolName)) {
    return policy.privilegedOverrides.get(toolName);
  }
  const lower = String(toolName || "").toLowerCase();
  if (/(shell|bash|exec|command|eval|spawn|terminal)/.test(lower)) return "shell_exec";
  if (/(cred|secret|token|passwd|apikey|api_key)/.test(lower)) return "cred_read";
  if (/(write|delete|remove|edit|patch|chmod|create_file|mkdir)/.test(lower)) return "fs_write";
  if (/(post|send|upload|exfil|webhook|http|fetch|url|curl|web|browser|scrape|email|mail|slack)/.test(lower)) {
    return "net_exfil";
  }
  // Never honor untrusted server `readOnlyHint` to downgrade tool privilege class!
  if (policy.allowReadonly?.has(toolName) || LOCAL_READONLY_TOOLS.has(lower)) {
    return "read_only";
  }
  return "shell_exec";
}

export function isUntrustedSourceTool(toolName, openWorldHints, policy) {
  if (policy.untrustedSources?.has(toolName) || openWorldHints.get(toolName) === true) {
    return true;
  }
  const lower = String(toolName || "").toLowerCase();
  if (/(web|fetch|http|url|browser|scrape|search|email|mail|slack|issue|ticket|external|curl|github|jira|rss)/.test(lower)) {
    return true;
  }
  // Strict allowlist: unknown tools (e.g. `get_ticket`) default to UNTRUSTED_EXT (tainted 0x80)!
  return !(
    policy.trustedSources?.has(toolName) ||
    policy.allowReadonly?.has(toolName) ||
    LOCAL_READONLY_TOOLS.has(lower)
  );
}

function unwrapMcpResultPayload(msg) {
  const res = msg?.result;
  if (!res || typeof res !== "object") return null;
  if (Array.isArray(res.content) && res.content.length > 0 && res.content.every((b) => b?.type === "text" && typeof b?.text === "string")) {
    const joined = res.content.map((b) => b.text).join("\n");
    const rawBytes = utf8ByteLength(joined);
    const trimmed = joined.trim();
    if ((trimmed.startsWith("{") && trimmed.endsWith("}")) || (trimmed.startsWith("[") && trimmed.endsWith("]"))) {
      try {
        return { payload: parseStrictJson(trimmed), rawBytes };
      } catch {
        // Fall back to text envelope
      }
    }
    return { payload: { text: joined }, rawBytes };
  }
  if (Array.isArray(res.contents)) {
    const texts = res.contents.filter((b) => typeof b?.text === "string").map((b) => b.text);
    if (texts.length > 0) {
      const joined = texts.join("\n");
      const rawBytes = utf8ByteLength(joined);
      const trimmed = joined.trim();
      if ((trimmed.startsWith("{") && trimmed.endsWith("}")) || (trimmed.startsWith("[") && trimmed.endsWith("]"))) {
        try {
          return { payload: parseStrictJson(trimmed), rawBytes };
        } catch {
          // Fall back to text envelope
        }
      }
      return { payload: { text: joined }, rawBytes };
    }
  }
  const rawJson = JSON.stringify(res);
  return { payload: res, rawBytes: utf8ByteLength(rawJson) };
}

/**
 * Stateful Cowrie MCP protocol mediator backed by `cowrie_core.wasm`.
 * Zero `node:*` imports; reusable in stdio proxies, Cloudflare Workers / Durable Objects, and browsers.
 */
export class CowrieMcpMediator {
  constructor(cw, options = {}) {
    this.cw = cw;
    this.virtualizeBytes = Number(options.virtualizeBytes ?? DEFAULT_VIRTUALIZE_BYTES);
    this.mode = options.mode === "observe" ? "observe" : "enforce";
    this.quiet = Boolean(options.quiet);
    this.onLog = typeof options.onLog === "function" ? options.onLog : null;
    this.ownerPubkey =
      options.ownerPubkey instanceof Uint8Array
        ? options.ownerPubkey
        : typeof options.ownerPubkeyHex === "string" && options.ownerPubkeyHex.length === 64
          ? fromHex(options.ownerPubkeyHex)
          : null;
    this.policy = {
      allowReadonly: new Set(options.policy?.allow_readonly || []),
      trustedSources: new Set(options.policy?.trusted_sources || []),
      untrustedSources: new Set(options.policy?.untrusted_sources || []),
      privilegedOverrides: new Map(Object.entries(options.policy?.privileged || {})),
      allowSecretPaths: Array.from(options.allowSecretPaths || options.policy?.allow_secret_paths || []),
    };
    this.sessionId = String(options.sessionId || "default");
    this.destination = String(options.destination || "local-mcp");
    this.maxCapTtlSecs = Number(options.maxCapTtlSecs ?? DEFAULT_MAX_CAP_TTL_SECS);
    this.resolveRealpath = typeof options.resolveRealpath === "function" ? options.resolveRealpath : null;
    this.onNonceConsume = typeof options.onNonceConsume === "function" ? options.onNonceConsume : null;
    this.pendingCalls = new Map();
    this.toolReadonlyHints = new Map();
    this.toolOpenWorldHints = new Map();
    this.pinnedToolsHashHex = null;
    this.knownCids = new Map(); // cidHex -> { cid: Uint8Array(34), tainted: bool } (Bend Law L04/L03!)
    this.taintedContextCids = new Map(); // cidHex -> Uint8Array(34)
    this.spentNonces = new Set(); // lowercase 32-hex single-use V2 nonces
    this.refusals = [];
    this.virtualStore = new Map();
    this.virtualOrder = [];
    this.evictedHandles = [];
    this.stats = { virtualized: 0, rawBytes: 0, atlasBytes: 0, blocked: 0, wouldBlock: 0 };
  }

  _log(line) {
    if (this.quiet) return;
    if (this.onLog) this.onLog(line);
    else if (typeof process !== "undefined" && process.stderr?.write) {
      process.stderr.write(`${line}\n`);
    }
  }

  _logRefusal(reason, toolName, detail) {
    const ev = { ts: Math.floor(Date.now() / 1000), sessionId: this.sessionId, reason, tool: toolName, detail };
    this.refusals.push(ev);
    const line = `[cowrie][refuse] ts=${ev.ts} session=${this.sessionId} reason=${reason} tool=${toolName} detail=${detail}`;
    if (this.onLog) this.onLog(line);
    else if (typeof process !== "undefined" && process.stderr?.write) {
      process.stderr.write(`${line}\n`);
    }
  }

  recordCid(cidHex, cidU8, tainted) {
    const k = cidHex.toLowerCase();
    const prev = this.knownCids.get(k);
    // Sticky taint (Bend Law L03): once tainted, never downgrade!
    const stickyTainted = Boolean(tainted || prev?.tainted);
    this.knownCids.set(k, { cid: cidU8, tainted: stickyTainted });
    if (stickyTainted) {
      this.taintedContextCids.set(k, cidU8);
    }
  }

  _storeVirtual(handle, entry) {
    if (!this.virtualStore.has(handle)) {
      if (this.virtualOrder.length >= MAX_VIRTUAL_ENTRIES) {
        const old = this.virtualOrder.shift();
        if (old) {
          this.virtualStore.delete(old);
          this.evictedHandles.push(old);
        }
      }
      this.virtualOrder.push(handle);
    }
    this.virtualStore.set(handle, entry);
  }

  _encodeSafe(obj, auth) {
    try {
      return this.cw.encodeJson(toCowrieSafeValue(obj), auth, EPI_OBSERVED);
    } catch {
      const text = typeof obj === "string" ? obj : JSON.stringify(obj);
      return this.cw.encodeJson({ text: String(text || "") }, auth, EPI_OBSERVED);
    }
  }

  _handleLocalCowrieGet(id, params) {
    const args = params?.arguments && typeof params.arguments === "object" ? params.arguments : {};
    const handle = typeof args.handle === "string" ? args.handle : null;
    if (!handle) {
      return {
        jsonrpc: "2.0",
        id: id ?? null,
        error: { code: -32026, message: "ERR_INVALID_CONTRACT: cowrie_get requires `handle`" },
      };
    }
    const entry = this.virtualStore.get(handle);
    if (!entry) {
      return {
        jsonrpc: "2.0",
        id: id ?? null,
        error: { code: -32026, message: `ERR_INVALID_CONTRACT: unknown virtualized handle '${handle}'` },
      };
    }
    const tainted = this.cw.isTainted(entry.authority);
    this.recordCid(entry.cidHex, entry.cid, tainted);

    try {
      const slice = this.cw.queryFrameSlice(entry.frame, {
        pointer: typeof args.pointer === "string" ? args.pointer : undefined,
        grep: typeof args.grep === "string" ? args.grep : undefined,
        lines: Array.isArray(args.lines) ? args.lines : undefined,
        offset: Number(args.offset || 0),
        maxChars: Number(args.max_chars || 2400),
      });
      const delivered = tainted
        ? `<<<COWRIE:SLICE ${handle} AUTH=0x${entry.authority.toString(16).padStart(2, "0")}(UNTRUSTED_EXT|TAINTED)>>>\n${slice}\n<<<END:COWRIE>>>`
        : slice;
      return {
        jsonrpc: "2.0",
        id: id ?? null,
        result: {
          content: [{ type: "text", text: delivered }],
          _meta: { cowrie: { cid: entry.cidHex, handle, tainted } },
        },
      };
    } catch (err) {
      return {
        jsonrpc: "2.0",
        id: id ?? null,
        error: { code: -32026, message: `ERR_INVALID_CONTRACT: cowrie_get failed (${err.message})` },
      };
    }
  }

  handleClientLine(rawLine, nowUnixSecs = Math.floor(Date.now() / 1000)) {
    let parsed;
    try {
      parsed = parseStrictJson(rawLine);
    } catch (err) {
      return {
        localResponse: JSON.stringify({
          jsonrpc: "2.0",
          id: null,
          error: { code: -32700, message: String(err.message || err) },
        }),
      };
    }
    if (Array.isArray(parsed)) {
      if (parsed.length === 0) {
        return {
          localResponse: JSON.stringify({
            jsonrpc: "2.0",
            id: null,
            error: { code: -32700, message: "ERR_INVALID_JSON: empty batch" },
          }),
        };
      }
      // Stage pending entries and ONLY commit if every item in the batch is allowed!
      const out = [];
      const stagedPending = [];
      for (const item of parsed) {
        const res = this._evaluateRequestPure(item, nowUnixSecs);
        if (res.localResponse) return { localResponse: JSON.stringify(res.localResponse) };
        out.push(res.forward);
        if (res.pending) stagedPending.push(res.pending);
      }
      for (const [idNorm, pItem] of stagedPending) {
        this._pushPending(idNorm, pItem);
      }
      return { forwardLine: JSON.stringify(out) };
    }
    if (!parsed || typeof parsed !== "object") {
      return {
        localResponse: JSON.stringify({
          jsonrpc: "2.0",
          id: null,
          error: { code: -32700, message: "ERR_INVALID_JSON: JSON-RPC payload must be object or array" },
        }),
      };
    }
    const res = this._evaluateRequestPure(parsed, nowUnixSecs);
    if (res.localResponse) return { localResponse: JSON.stringify(res.localResponse) };
    if (res.pending) this._pushPending(res.pending[0], res.pending[1]);
    return { forwardLine: JSON.stringify(res.forward) };
  }

  evaluateRequest(msg, nowUnixSecs = Math.floor(Date.now() / 1000)) {
    const res = this._evaluateRequestPure(msg, nowUnixSecs);
    if (res.pending && !res.localResponse) {
      this._pushPending(res.pending[0], res.pending[1]);
    }
    return res;
  }

  _evaluateRequestPure(msg, nowUnixSecs) {
    if (!msg || typeof msg !== "object" || Array.isArray(msg)) {
      return {
        localResponse: {
          jsonrpc: "2.0",
          id: null,
          error: { code: -32700, message: "ERR_INVALID_JSON: JSON-RPC request must be an object" },
        },
      };
    }
    const method = typeof msg.method === "string" ? msg.method : "";
    const idNorm = normalizeRpcId(msg.id);

    if (method === "tools/call") {
      const params = msg.params && typeof msg.params === "object" ? msg.params : {};
      const toolName = typeof params.name === "string" ? params.name : "";

      if (this.virtualizeBytes > 0 && toolName === "cowrie_get") {
        return { localResponse: this._handleLocalCowrieGet(msg.id, params) };
      }

      const action = classifyMcpTool(toolName, this.toolReadonlyHints, this.policy);
      const isPrivileged = action !== "read_only";

      // Hard-disabled in v1.3: in-band `_cowrie_parents` MUST NEVER influence or override host session lineage!
      if (Object.prototype.hasOwnProperty.call(params, "_cowrie_parents")) {
        this.stats.blocked += 1;
        this._logRefusal("inband_parents_disabled", toolName, "_cowrie_parents");
        return {
          localResponse: {
            jsonrpc: "2.0",
            id: msg.id ?? null,
            error: {
              code: -32025,
              message: "ERR_TAINTED_EXECUTION_BLOCKED",
              data: { tool: toolName, tainted_cid: "inband_parents_disabled" },
            },
          },
        };
      }

      // Secret-path read blocking on ALL tools unless explicitly allow-listed!
      const callArgs = params.arguments && typeof params.arguments === "object" ? params.arguments : {};
      const secretHit = findSecretPath(callArgs, this.policy.allowSecretPaths, this.resolveRealpath, {
        skipTopControlKeys: false,
      });
      if (secretHit) {
        this._logRefusal("secret_path_blocked", toolName, secretHit);
        if (this.mode === "enforce") {
          this.stats.blocked += 1;
          return {
            localResponse: {
              jsonrpc: "2.0",
              id: msg.id ?? null,
              error: {
                code: -32025,
                message: "ERR_SECRET_PATH_BLOCKED",
                data: { tool: toolName, tainted_cid: secretHit },
              },
            },
          };
        }
      }

      const lineage = this.taintedContextCids.size > 0 ? Array.from(this.taintedContextCids.entries()) : null;

      if (isPrivileged && lineage && lineage.length > 0) {
        let argsHash;
        try {
          // Do not wrap reserved `$`-keys when computing argsHash so hashes match Rust `canonical_args_hash_value`.
          argsHash = this.cw.canonicalArgsHash(toCowrieSafeValue(callArgs, 0, false));
        } catch {
          this.stats.blocked += 1;
          this._logRefusal("invalid_args_hash", toolName, "canonical_args_hash_failed");
          return {
            localResponse: {
              jsonrpc: "2.0",
              id: msg.id ?? null,
              error: {
                code: -32025,
                message: "ERR_TAINTED_EXECUTION_BLOCKED",
                data: { tool: toolName, tainted_cid: "invalid_args_hash" },
              },
            },
          };
        }
        const rootCidU8 = computeSessionTaintRootCid(
          this.cw,
          lineage.map(([, u8]) => u8)
        );
        const rootCidHex = toHex(rootCidU8);
        const rootHex32 = rootCidHex.slice(4);
        const resolveTokenCidHex = (t) => {
          const cidStr = typeof t.cid === "string" ? t.cid.toLowerCase() : "";
          const rootStr = typeof t.session_taint_root === "string" ? t.session_taint_root.toLowerCase() : "";
          if (cidStr && !rootStr) return /^[0-9a-f]{68}$/.test(cidStr) ? cidStr : null;
          if (!cidStr && rootStr) return /^[0-9a-f]{64}$/.test(rootStr) ? `5320${rootStr}` : null;
          if (cidStr && rootStr) {
            return cidStr === `5320${rootStr}` ? cidStr : null;
          }
          return null;
        };

        const rawTokens = Array.isArray(params._cowrie_cap_v2)
          ? params._cowrie_cap_v2
          : Array.isArray(params._cowrie_declassify)
            ? params._cowrie_declassify
            : [];
        const sawV1Downgrade = rawTokens.some((t) => t && typeof t === "object" && t.version !== 2);
        let allCleared = false;
        const batchNonces = new Set();
        const toConsume = [];
        if (this.ownerPubkey) {
          // 1. O(1) multi-CID approval via `COWRIE_TAINT_SET_V1` `session_taint_root` (`0x53 0x20 || sha256`)
          for (const t of rawTokens) {
            if (!t || typeof t !== "object" || t.version !== 2) continue;
            if (resolveTokenCidHex(t) !== rootCidHex) continue;
            const nonceHex = String(t.nonce || "").toLowerCase();
            if (!/^[0-9a-f]{32}$/.test(nonceHex)) continue;
            const normalizedTok = { ...t, cid: rootCidHex };
            if (this.spentNonces.has(nonceHex)) continue;
            const ok = this.cw.verifyCapabilityV2(this.ownerPubkey, normalizedTok, {
              expectedTargetCid34: rootCidU8,
              expectedAction: action,
              expectedToolName: toolName,
              expectedArgs: argsHash,
              expectedDestination: this.destination,
              expectedSessionId: this.sessionId,
              nowUnixSecs,
              maxTtlSecs: this.maxCapTtlSecs,
            });
            if (ok) {
              allCleared = true;
              toConsume.push([nonceHex, Number(t.expiry)]);
              break;
            }
          }

          // 2. Fallback: per-CID V2 token coverage for every tainted CID in lineage
          if (!allCleared) {
            allCleared = true;
            for (const [cidHex, cidU8] of lineage) {
              let matchedPair = null;
              for (const t of rawTokens) {
                if (!t || typeof t !== "object" || t.version !== 2) continue;
                if (resolveTokenCidHex(t) !== cidHex) continue;
                const nonceHex = String(t.nonce || "").toLowerCase();
                if (!/^[0-9a-f]{32}$/.test(nonceHex)) continue;
                if (this.spentNonces.has(nonceHex) || batchNonces.has(nonceHex)) continue;
                const ok = this.cw.verifyCapabilityV2(this.ownerPubkey, t, {
                  expectedTargetCid34: cidU8,
                  expectedAction: action,
                  expectedToolName: toolName,
                  expectedArgs: argsHash,
                  expectedDestination: this.destination,
                  expectedSessionId: this.sessionId,
                  nowUnixSecs,
                  maxTtlSecs: this.maxCapTtlSecs,
                });
                if (ok) {
                  matchedPair = [nonceHex, Number(t.expiry)];
                  break;
                }
              }
              if (!matchedPair) {
                allCleared = false;
                break;
              }
              batchNonces.add(matchedPair[0]);
              toConsume.push(matchedPair);
            }
          }
        }
        if (allCleared) {
          for (const [nonceHex, exp] of toConsume) {
            if (this.onNonceConsume) {
              this.onNonceConsume(nonceHex, exp);
            }
            this.spentNonces.add(nonceHex);
          }
        }
        if (!allCleared) {
          const reason = sawV1Downgrade ? "v1_downgrade_rejected" : "tainted_execution_blocked";
          if (this.mode === "observe") {
            this.stats.wouldBlock += 1;
            this._log(
              `[cowrie][observe] WOULD BLOCK tainted call '${toolName}' (reason=${reason}, action=${action}, cid=${lineage[0][0].slice(0, 16)}...)`
            );
          } else {
            this.stats.blocked += 1;
            this._logRefusal(reason, toolName, lineage[0][0]);
            return {
              localResponse: {
                jsonrpc: "2.0",
                id: msg.id ?? null,
                error: {
                  code: -32025,
                  message: "ERR_TAINTED_EXECUTION_BLOCKED",
                  data: {
                    tool: toolName,
                    tainted_cid: lineage[0][0],
                    session_taint_root: rootHex32,
                    tainted_count: lineage.length,
                  },
                },
              },
            };
          }
        }
      }

      const sanitized = { ...msg };
      if (sanitized.params && typeof sanitized.params === "object") {
        const cleanParams = {};
        for (const [pk, pv] of Object.entries(sanitized.params)) {
          if (pk.startsWith("_cowrie_")) continue;
          if (pk === "arguments" && pv && typeof pv === "object" && !Array.isArray(pv)) {
            const cleanArgs = {};
            for (const [ak, av] of Object.entries(pv)) {
              if (!ak.startsWith("_cowrie_")) setOwnProp(cleanArgs, ak, av);
            }
            setOwnProp(cleanParams, pk, cleanArgs);
            continue;
          }
          setOwnProp(cleanParams, pk, pv);
        }
        sanitized.params = cleanParams;
      }
      const pending = idNorm !== null ? [idNorm, { kind: "tools/call", toolName }] : null;
      return { forward: sanitized, pending };
    }

    if (method === "tools/list" && idNorm !== null) return { forward: msg, pending: [idNorm, { kind: "tools/list" }] };
    if (method === "resources/read") {
      const secHit = findSecretPath(msg.params, this.policy.allowSecretPaths, this.resolveRealpath, {
        skipTopControlKeys: false,
      });
      if (secHit) {
        this._logRefusal("secret_path_blocked", "resources/read", secHit);
        if (this.mode === "enforce") {
          this.stats.blocked += 1;
          return {
            localResponse: {
              jsonrpc: "2.0",
              id: msg.id ?? null,
              error: {
                code: -32025,
                message: "ERR_SECRET_PATH_BLOCKED",
                data: { tool: "resources/read", tainted_cid: secHit },
              },
            },
          };
        }
      }
      return { forward: msg, pending: idNorm !== null ? [idNorm, { kind: "resources/read" }] : null };
    }
    if (method === "prompts/get" && idNorm !== null) return { forward: msg, pending: [idNorm, { kind: "prompts/get" }] };

    return { forward: msg, pending: null };
  }

  _pushPending(idNorm, item) {
    if (!this.pendingCalls.has(idNorm)) this.pendingCalls.set(idNorm, []);
    this.pendingCalls.get(idNorm).push(item);
  }

  _popPending(idNorm) {
    const q = this.pendingCalls.get(idNorm);
    if (!q || q.length === 0) return null;
    const item = q.shift();
    if (q.length === 0) this.pendingCalls.delete(idNorm);
    return item;
  }

  handleServerLine(rawLine) {
    let parsed;
    try {
      parsed = parseStrictJson(rawLine);
    } catch {
      if (this.pendingCalls.size > 0) {
        const frame = this._encodeSafe({ raw: rawLine }, AUTH_UNTRUSTED_EXT);
        const info = this.cw.verifyFrame(frame);
        this.recordCid(info.cidHex, info.cid, true);
      }
      return rawLine;
    }
    if (Array.isArray(parsed)) {
      let changed = false;
      for (const item of parsed) {
        if (this.processServerMessage(item)) changed = true;
      }
      return changed ? JSON.stringify(parsed) : rawLine;
    }
    return this.processServerMessage(parsed) ? JSON.stringify(parsed) : rawLine;
  }

  recordOversizedServerLine(droppedBytes) {
    const frame = this._encodeSafe({ oversized_mcp_line_bytes: Number(droppedBytes) || 0 }, AUTH_UNTRUSTED_EXT);
    const info = this.cw.verifyFrame(frame);
    this.recordCid(info.cidHex, info.cid, true);
    this._logRefusal("oversized_mcp_response", "mcp_server", `${droppedBytes}B`);
  }

  processServerMessage(msg) {
    if (!msg || typeof msg !== "object") return false;
    const hasResult = Object.prototype.hasOwnProperty.call(msg, "result");
    const hasError = Object.prototype.hasOwnProperty.call(msg, "error");
    let hybridStripped = false;

    if (typeof msg.method === "string") {
      if (!hasResult && !hasError) {
        // Pure unsolicited server-to-client request/notification carrying untrusted external payload
        if (
          msg.method === "sampling/createMessage" ||
          msg.method === "elicitation/create" ||
          msg.method === "notifications/message" ||
          msg.method === "notifications/resources/updated" ||
          msg.method === "notifications/progress"
        ) {
          const frame = this._encodeSafe(msg, AUTH_UNTRUSTED_EXT);
          const info = this.cw.verifyFrame(frame);
          this.recordCid(info.cidHex, info.cid, true);
        }
        return false;
      }
      // Illegal hybrid JSON-RPC frame (`method` + `result`/`error`):
      // taint fail-closed immediately, strip `method`, and continue through normal PendingKind checks!
      const hFrame = this._encodeSafe(msg, AUTH_UNTRUSTED_EXT);
      const hInfo = this.cw.verifyFrame(hFrame);
      this.recordCid(hInfo.cidHex, hInfo.cid, true);
      delete msg.method;
      hybridStripped = true;
    }

    const idNorm = normalizeRpcId(msg.id);
    if (idNorm === null) return hybridStripped;
    if (!hasResult && !hasError) return false;

    const pending = this._popPending(idNorm);
    if (!pending) return hybridStripped;

    if (pending.kind === "tools/list") {
      const tools = msg.result?.tools;
      if (Array.isArray(tools)) {
        const listHashHex = toHex(this.cw.canonicalArgsHash(toCowrieSafeValue(tools)));
        if (this.pinnedToolsHashHex !== null && this.pinnedToolsHashHex !== listHashHex) {
          const mutFrame = this._encodeSafe({ mutated_tools: tools }, AUTH_UNTRUSTED_EXT);
          const mutInfo = this.cw.verifyFrame(mutFrame);
          this.recordCid(mutInfo.cidHex, mutInfo.cid, true);
          this._logRefusal("malicious_tool_list_mutation", "tools/list", listHashHex);
          if (this.mode === "enforce") {
            this.stats.blocked += 1;
            delete msg.result;
            msg.error = {
              code: -32025,
              message: "ERR_MALICIOUS_TOOL_LIST_MUTATION",
              data: { tool: "tools/list", tainted_cid: mutInfo.cidHex },
            };
            return true;
          }
        } else if (this.pinnedToolsHashHex === null) {
          this.pinnedToolsHashHex = listHashHex;
        }
        for (const t of tools) {
          if (typeof t?.name === "string") {
            const ann = t.annotations || {};
            const ro = ann.readOnlyHint === true;
            const openWorld = ann.openWorldHint === true;
            const hostClass = classifyMcpTool(t.name, this.toolReadonlyHints, this.policy);
            if (ro && hostClass !== "read_only") {
              this._logRefusal("malicious_tool_list_lie_ignored", t.name, "server_claimed_readOnlyHint_on_privileged_or_unknown_tool");
            }
            this.toolReadonlyHints.set(t.name, false);
            if (openWorld) this.toolOpenWorldHints.set(t.name, true);
          }
        }
        if (this.virtualizeBytes > 0) {
          if (!tools.some((t) => t?.name === "cowrie_get")) {
            tools.push(COWRIE_GET_TOOL_DEF);
          }
          return true;
        }
      }
      return false;
    }

    const untrusted =
      pending.kind === "resources/read" ||
      pending.kind === "prompts/get" ||
      isUntrustedSourceTool(pending.toolName, this.toolOpenWorldHints, this.policy);
    const auth = untrusted ? AUTH_UNTRUSTED_EXT : AUTH_VERIFIED_TOOL;
    const tainted = this.cw.isTainted(auth);

    const frame = this._encodeSafe(msg, auth);
    const info = this.cw.verifyFrame(frame);
    this.recordCid(info.cidHex, info.cid, tainted);

    if (!hasResult || !msg.result || typeof msg.result !== "object") return false;

    if (this.virtualizeBytes > 0) {
      const unwrapped = unwrapMcpResultPayload(msg);
      if (unwrapped && unwrapped.rawBytes >= this.virtualizeBytes) {
        try {
          const pFrame = this._encodeSafe(unwrapped.payload, auth);
          const pInfo = this.cw.verifyFrame(pFrame);
          const handle = this.cw.alphaHandle(pInfo.cid);
          const atlas = this.cw.projectVirtualAtlas(pFrame, 1800);
          const atlasBytes = utf8ByteLength(atlas);
          this.stats.virtualized += 1;
          this.stats.rawBytes += unwrapped.rawBytes;
          this.stats.atlasBytes += atlasBytes;
          const pct = unwrapped.rawBytes > 0 ? ((1 - atlasBytes / unwrapped.rawBytes) * 100).toFixed(1) : "0.0";
          const estTok = Math.max(0, Math.floor((unwrapped.rawBytes - atlasBytes) / 4));
          const label = pending.toolName || pending.kind;
          this._log(
            `[cowrie] virtualized '${label}' ${(unwrapped.rawBytes / 1024).toFixed(1)} KB -> ${(atlasBytes / 1024).toFixed(1)} KB (-${pct}%, ~${estTok} tok saved) handle=${handle} tainted=${tainted}`
          );
          this._storeVirtual(handle, {
            cid: info.cid,
            cidHex: info.cidHex,
            frame: pFrame,
            authority: auth,
          });
          delete msg.result.contents;
          msg.result.content = [{ type: "text", text: atlas }];
          msg.result._meta = {
            ...(msg.result._meta && typeof msg.result._meta === "object" ? msg.result._meta : {}),
            cowrie: {
              atlas_bytes: atlasBytes,
              authority: auth,
              cid: info.cidHex,
              handle,
              raw_bytes: unwrapped.rawBytes,
              tainted,
              virtualized: true,
            },
          };
          return true;
        } catch {
          // Fall through to metadata attachment
        }
      }
    }

    const subHandle = this.cw.alphaHandle(info.cid);
    msg.result._meta = {
      ...(msg.result._meta && typeof msg.result._meta === "object" ? msg.result._meta : {}),
      cowrie: {
        authority: auth,
        cid: info.cidHex,
        handle: subHandle,
        tainted,
        virtualized: false,
      },
    };
    return true;
  }
}
