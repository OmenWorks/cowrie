//! Three oracle adapters behind the uniform `Oracle` trait:
//!   - `rust`: direct `cowrie-core` FFI + strict decode/re-encode lockstep
//!   - `py`:   persistent wrapper around `tests/independent_cowr_oracle.py` (untouched)
//!   - `wasm`: persistent Node.js wrapper around `cowrie_core.wasm` + `wasm/cowrie.mjs`

pub mod python;
pub mod rust;
pub mod wasm;

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;

use crate::json::parse_json;
use crate::ops::{decode_hex, encode_hex};
use crate::oracle::{EvalContext, Outcome};

pub use python::PythonOracle;
pub use rust::RustOracle;
pub use wasm::WasmOracle;

/// Reusable persistent line-oriented JSONL subprocess bridge for external language oracles.
/// If spawning or the startup `{"ping":true}` handshake fails, `state` is `None` and every
/// `eval()` returns `Outcome::unavailable()` (`UNAVAILABLE`, never `PASS`).
pub(crate) struct JsonlSubprocess {
    state: Mutex<SubprocessState>,
    label: String,
}

struct SubprocessState {
    live: Option<LiveChild>,
    detail: String,
}

struct LiveChild {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Drop for LiveChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl JsonlSubprocess {
    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            state: Mutex::new(SubprocessState {
                live: None,
                detail: reason.into(),
            }),
            label: "oracle".to_string(),
        }
    }

    pub fn spawn(program: &str, args: &[String], label: &str) -> Self {
        let mut cmd = Command::new(program);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                return Self::unavailable(format!("failed to spawn {} ({}): {}", label, program, e));
            }
        };

        let mut stdin = match child.stdin.take() {
            Some(s) => s,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                return Self::unavailable(format!("{}: missing stdin pipe", label));
            }
        };
        let stdout_raw = match child.stdout.take() {
            Some(s) => s,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                return Self::unavailable(format!("{}: missing stdout pipe", label));
            }
        };
        let mut stdout = BufReader::new(stdout_raw);

        // Startup ping/ready handshake
        if writeln!(stdin, "{{\"ping\":true}}").is_err() || stdin.flush().is_err() {
            let _ = child.kill();
            let _ = child.wait();
            return Self::unavailable(format!("{}: failed ping write", label));
        }

        let mut line = String::new();
        match stdout.read_line(&mut line) {
            Ok(n) if n > 0 => match parse_json(line.trim()) {
                Ok(v) if v.get("ready").and_then(|x| x.as_bool()) == Some(true) => {
                    let lean_note = if v.get("lean").and_then(|x| x.as_bool()) == Some(true) {
                        " + Lean 4.34 lockstep"
                    } else {
                        ""
                    };
                    Self {
                        state: Mutex::new(SubprocessState {
                            live: Some(LiveChild {
                                child,
                                stdin,
                                stdout,
                            }),
                            detail: format!("available ({}{})", label, lean_note),
                        }),
                        label: label.to_string(),
                    }
                }
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    Self::unavailable(format!("{}: unexpected handshake '{}'", label, line.trim()))
                }
            },
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                Self::unavailable(format!("{}: process exited before ready", label))
            }
        }
    }

    pub fn is_available(&self) -> bool {
        self.state.lock().map(|g| g.live.is_some()).unwrap_or(false)
    }

    pub fn detail(&self) -> String {
        self.state
            .lock()
            .map(|g| g.detail.clone())
            .unwrap_or_else(|_| format!("{}: subprocess mutex poisoned", self.label))
    }

    pub fn eval(&self, bytes: &[u8]) -> Outcome {
        self.eval_with_ctx(bytes, &EvalContext::default())
    }

    pub fn eval_with_ctx(&self, bytes: &[u8], ctx: &EvalContext<'_>) -> Outcome {
        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(_) => return Outcome::unavailable(),
        };
        let live = match guard.live.as_mut() {
            Some(c) => c,
            None => return Outcome::unavailable(),
        };

        let hex = encode_hex(bytes);
        let mut req = format!("{{\"hex\":\"{}\"", hex);
        if let Some(c) = ctx.container {
            req.push_str(&format!(",\"container\":\"{}\"", c));
        }
        if let Some(k) = ctx.hmac_key {
            req.push_str(&format!(",\"hmac_key_hex\":\"{}\"", encode_hex(k)));
        }
        req.push('}');

        if writeln!(live.stdin, "{}", req).is_err() || live.stdin.flush().is_err() {
            guard.live = None;
            guard.detail = format!("{}: subprocess stdin write failed", self.label);
            return Outcome::unavailable();
        }

        let mut line = String::new();
        match live.stdout.read_line(&mut line) {
            Ok(n) if n > 0 => parse_outcome_line(line.trim()),
            _ => {
                guard.live = None;
                guard.detail = format!("{}: subprocess exited unexpectedly", self.label);
                Outcome::unavailable()
            }
        }
    }
}

fn parse_outcome_line(line: &str) -> Outcome {
    let val = match parse_json(line) {
        Ok(v) => v,
        Err(_) => return Outcome::unavailable(),
    };
    let code = match val.get("code") {
        Some(x) if !x.is_null() => match x.as_u64().and_then(|u| u32::try_from(u).ok()) {
            Some(c) => Some(c),
            None => return Outcome::unavailable(),
        },
        _ => return Outcome::unavailable(),
    };
    let cid = match val.get("cid_hex").and_then(|x| x.as_str()) {
        Some(h) => match decode_hex(h) {
            Ok(raw) if raw.len() == 34 => {
                let mut arr = [0u8; 34];
                arr.copy_from_slice(&raw);
                Some(arr)
            }
            _ => None,
        },
        None => None,
    };
    let bytes = match val.get("bytes_hex").and_then(|x| x.as_str()) {
        Some(h) => decode_hex(h).ok(),
        None => None,
    };
    Outcome { code, cid, bytes }
}
