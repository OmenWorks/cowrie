//! JSONL case manifest parser.
//!
//! Schema per line:
//! `{id, cls, seed_hex, ops:[{op,off,len,val}], expect:{code|cid|accept|any_of:[...]}, oracles:[...], max_allocs, note}`

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::abi::AbiTable;
use crate::json::{parse_json, JsonVal};
use crate::ops::{decode_hex, derive_bytes, Op, OpKind};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expect {
    pub code: Option<u32>,
    pub cid: Option<[u8; 34]>,
    pub accept: Option<bool>,
    pub any_of: Option<Vec<u32>>,
}

impl Expect {
    pub fn describe(&self, abi: &AbiTable) -> String {
        if let Some(c) = self.code {
            return format!("{}({})", abi.name_for_code(c), c);
        }
        if let Some(ref cid) = self.cid {
            let hex = crate::ops::encode_hex(&cid[..6]);
            return format!("ACCEPT(cid={}..)", hex);
        }
        if self.accept == Some(true) {
            return "ACCEPT(0)".to_string();
        }
        if let Some(ref list) = self.any_of {
            let names: Vec<String> = list
                .iter()
                .map(|&c| format!("{}({})", abi.name_for_code(c), c))
                .collect();
            return format!("ANY[{}]", names.join("|"));
        }
        "UNSPECIFIED".to_string()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub id: String,
    pub cls: String,
    pub seed_hex: String,
    pub ops: Vec<Op>,
    pub expect: Expect,
    pub oracles: Vec<String>,
    pub max_allocs: Option<usize>,
    pub min_allocs: Option<usize>,
    pub container: Option<String>,
    pub hmac_key_hex: Option<String>,
    pub provenance: Option<String>,
    pub note: String,
}

impl Case {
    pub fn derive_payload(&self) -> Result<Vec<u8>, String> {
        derive_bytes(&self.seed_hex, &self.ops)
            .map_err(|e| format!("case '{}' payload derivation failed: {}", self.id, e))
    }

    pub fn decode_hmac_key(&self) -> Result<Option<Vec<u8>>, String> {
        match &self.hmac_key_hex {
            Some(h) => decode_hex(h)
                .map(Some)
                .map_err(|e| format!("case '{}' hmac_key_hex decode failed: {}", self.id, e)),
            None => Ok(None),
        }
    }
}

pub fn load_manifest_path(path: &Path, abi: &AbiTable) -> Result<Vec<Case>, String> {
    let cases = if path.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(path)
            .map_err(|e| format!("failed to read dir {}: {}", path.display(), e))?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("jsonl"))
            .collect();
        files.sort();
        let mut all = Vec::new();
        for f in files {
            all.extend(load_jsonl_file(&f, abi)?);
        }
        all
    } else {
        load_jsonl_file(path, abi)?
    };
    if cases.is_empty() {
        return Err(format!("manifest {} contained 0 cases", path.display()));
    }
    let mut seen: HashSet<String> = HashSet::with_capacity(cases.len());
    for c in &cases {
        if !seen.insert(c.id.clone()) {
            return Err(format!(
                "case '{}': duplicate case id in manifest {}",
                c.id,
                path.display()
            ));
        }
    }
    Ok(cases)
}

pub fn load_jsonl_file(path: &Path, abi: &AbiTable) -> Result<Vec<Case>, String> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
    parse_jsonl_str(&content, &path.display().to_string(), abi)
}

pub fn parse_jsonl_str(content: &str, source_label: &str, abi: &AbiTable) -> Result<Vec<Case>, String> {
    let mut cases = Vec::new();
    for (line_no, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let val = parse_json(line)
            .map_err(|e| format!("{}:{}: JSON parse error: {}", source_label, line_no + 1, e))?;
        let case = parse_case(&val, abi)
            .map_err(|e| format!("{}:{}: {}", source_label, line_no + 1, e))?;
        cases.push(case);
    }
    Ok(cases)
}

fn resolve_code_val(v: &JsonVal, abi: &AbiTable) -> Result<u32, String> {
    if let Some(s) = v.as_str() {
        abi.code_for_name(s)
            .ok_or_else(|| format!("unknown error code name '{}'", s))
    } else if let Some(u) = v.as_u64() {
        u32::try_from(u).map_err(|_| format!("error code out of range: {}", u))
    } else {
        Err(format!("expected string or integer error code, got {:?}", v))
    }
}

fn parse_case(v: &JsonVal, abi: &AbiTable) -> Result<Case, String> {
    let id = v
        .get("id")
        .and_then(|x| x.as_str())
        .ok_or_else(|| "case missing string `id`".to_string())?
        .to_string();
    if id.trim().is_empty() {
        return Err("case has empty `id`".to_string());
    }
    let cls = v
        .get("cls")
        .and_then(|x| x.as_str())
        .ok_or_else(|| format!("case '{}' missing string `cls`", id))?
        .to_string();
    let seed_hex = v
        .get("seed_hex")
        .and_then(|x| x.as_str())
        .ok_or_else(|| format!("case '{}' missing string `seed_hex`", id))?
        .to_string();

    let mut ops = Vec::new();
    if let Some(ops_val) = v.get("ops") {
        if !ops_val.is_null() {
            let arr = ops_val
                .as_arr()
                .ok_or_else(|| format!("case '{}': `ops` must be an array", id))?;
            for (i, item) in arr.iter().enumerate() {
                let kind_str = item
                    .get("op")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| format!("case '{}' op[{}] missing `op`", id, i))?;
                let op = OpKind::parse(kind_str)
                    .map_err(|e| format!("case '{}' op[{}]: {}", id, i, e))?;
                let off = match item.get("off") {
                    None => None,
                    Some(x) if x.is_null() => None,
                    Some(x) => Some(
                        x.as_usize()
                            .ok_or_else(|| format!("case '{}' op[{}] bad `off`", id, i))?,
                    ),
                };
                let len = match item.get("len") {
                    None => None,
                    Some(x) if x.is_null() => None,
                    Some(x) => Some(
                        x.as_usize()
                            .ok_or_else(|| format!("case '{}' op[{}] bad `len`", id, i))?,
                    ),
                };
                let val = match item.get("val") {
                    None => None,
                    Some(x) if x.is_null() => None,
                    Some(x) => {
                        let s = x
                            .as_str()
                            .ok_or_else(|| format!("case '{}' op[{}] `val` must be hex string", id, i))?;
                        Some(decode_hex(s).map_err(|e| format!("case '{}' op[{}] val: {}", id, i, e))?)
                    }
                };
                ops.push(Op { op, off, len, val });
            }
        }
    }

    let exp_v = v
        .get("expect")
        .ok_or_else(|| format!("case '{}' missing `expect` object", id))?;
    let code = match exp_v.get("code") {
        None => None,
        Some(x) if x.is_null() => None,
        Some(x) => Some(
            resolve_code_val(x, abi)
                .map_err(|e| format!("case '{}': expect.code: {}", id, e))?,
        ),
    };
    let cid = match exp_v.get("cid") {
        None => None,
        Some(x) if x.is_null() => None,
        Some(x) => {
            let s = x
                .as_str()
                .ok_or_else(|| format!("case '{}': expect.cid must be hex string", id))?;
            let raw = decode_hex(s).map_err(|e| format!("case '{}': expect.cid: {}", id, e))?;
            if raw.len() != 34 {
                return Err(format!("case '{}': expect.cid must be 34 bytes, got {}", id, raw.len()));
            }
            let mut arr = [0u8; 34];
            arr.copy_from_slice(&raw);
            Some(arr)
        }
    };
    let accept = match exp_v.get("accept") {
        None => None,
        Some(x) if x.is_null() => None,
        Some(x) => Some(
            x.as_bool()
                .ok_or_else(|| format!("case '{}': expect.accept must be bool", id))?,
        ),
    };
    let any_of = match exp_v.get("any_of") {
        None => None,
        Some(x) if x.is_null() => None,
        Some(x) => {
            let arr = x
                .as_arr()
                .ok_or_else(|| format!("case '{}': expect.any_of must be array", id))?;
            let mut list = Vec::with_capacity(arr.len());
            for item in arr {
                list.push(
                    resolve_code_val(item, abi)
                        .map_err(|e| format!("case '{}': expect.any_of: {}", id, e))?,
                );
            }
            Some(list)
        }
    };
    if code.is_none() && cid.is_none() && accept.is_none() && any_of.is_none() {
        return Err(format!("case '{}': expect must specify code, cid, accept, or any_of", id));
    }

    let oracles = match v.get("oracles") {
        Some(x) if !x.is_null() => {
            let arr = x
                .as_arr()
                .ok_or_else(|| format!("case '{}': `oracles` must be array", id))?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(
                    item.as_str()
                        .ok_or_else(|| format!("case '{}': oracle name must be string", id))?
                        .to_string(),
                );
            }
            out
        }
        _ => vec!["rust".into(), "py".into(), "wasm".into()],
    };

    let max_allocs = match v.get("max_allocs") {
        None => None,
        Some(x) if x.is_null() => None,
        Some(x) => Some(
            x.as_usize()
                .ok_or_else(|| format!("case '{}': `max_allocs` must be non-negative int", id))?,
        ),
    };

    let min_allocs = match v.get("min_allocs") {
        None => None,
        Some(x) if x.is_null() => None,
        Some(x) => Some(
            x.as_usize()
                .ok_or_else(|| format!("case '{}': `min_allocs` must be non-negative int", id))?,
        ),
    };

    let container = match v.get("container") {
        None => None,
        Some(x) if x.is_null() => None,
        Some(x) => {
            let s = x
                .as_str()
                .ok_or_else(|| format!("case '{}': `container` must be string", id))?;
            match s {
                "cowr" | "cwrf" | "cwsp" | "cwal" => Some(s.to_string()),
                other => {
                    return Err(format!(
                        "case '{}': unknown `container` '{}' (expected cowr|cwrf|cwsp|cwal)",
                        id, other
                    ));
                }
            }
        }
    };

    let hmac_key_hex = match v.get("hmac_key_hex") {
        None => None,
        Some(x) if x.is_null() => None,
        Some(x) => {
            let s = x
                .as_str()
                .ok_or_else(|| format!("case '{}': `hmac_key_hex` must be hex string", id))?;
            decode_hex(s).map_err(|e| format!("case '{}': `hmac_key_hex`: {}", id, e))?;
            Some(s.to_string())
        }
    };

    let provenance = match v.get("provenance") {
        None => None,
        Some(x) if x.is_null() => None,
        Some(x) => Some(
            x.as_str()
                .ok_or_else(|| format!("case '{}': `provenance` must be string", id))?
                .to_string(),
        ),
    };

    let note = v
        .get("note")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();

    Ok(Case {
        id,
        cls,
        seed_hex,
        ops,
        expect: Expect {
            code,
            cid,
            accept,
            any_of,
        },
        oracles,
        max_allocs,
        min_allocs,
        container,
        hmac_key_hex,
        provenance,
        note,
    })
}
