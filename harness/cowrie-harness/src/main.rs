//! CLI runner for Cowrie adversarial differential harness.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use cowrie_harness::abi::AbiTable;
use cowrie_harness::adapters::{PythonOracle, RustOracle, WasmOracle};
use cowrie_harness::alloc_count::CountingAlloc;
use cowrie_harness::manifest::load_manifest_path;
use cowrie_harness::oracle::Oracle;
use cowrie_harness::runner::{print_failures, print_table, run_cases, write_witnesses, RunOptions};

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn default_repo_root() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = default_repo_root();
    let mut manifest_path = root.join("harness/cases");
    let mut err_codes_path = root.join("harness/err_codes.json");
    let mut witness_path = root.join("harness/witnesses.jsonl");
    let mut oracle_filter: Option<Vec<String>> = None;
    let mut verbose = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" | "-m" => {
                i += 1;
                match args.get(i) {
                    Some(p) => manifest_path = PathBuf::from(p),
                    None => {
                        eprintln!("ERROR [cli]: --manifest requires a path argument");
                        return ExitCode::from(2);
                    }
                }
            }
            "--err-codes" => {
                i += 1;
                match args.get(i) {
                    Some(p) => err_codes_path = PathBuf::from(p),
                    None => {
                        eprintln!("ERROR [cli]: --err-codes requires a path argument");
                        return ExitCode::from(2);
                    }
                }
            }
            "--oracles" => {
                i += 1;
                match args.get(i) {
                    Some(s) => {
                        let list: Vec<String> = s
                            .split(',')
                            .map(|x| x.trim().to_string())
                            .filter(|x| !x.is_empty())
                            .collect();
                        if list.is_empty() {
                            eprintln!("ERROR [cli]: --oracles requires at least one oracle name");
                            return ExitCode::from(2);
                        }
                        oracle_filter = Some(list);
                    }
                    None => {
                        eprintln!("ERROR [cli]: --oracles requires a comma-separated list");
                        return ExitCode::from(2);
                    }
                }
            }
            "--witness-out" => {
                i += 1;
                match args.get(i) {
                    Some(p) => witness_path = PathBuf::from(p),
                    None => {
                        eprintln!("ERROR [cli]: --witness-out requires a path argument");
                        return ExitCode::from(2);
                    }
                }
            }
            "--verbose" | "-v" => verbose = true,
            "--help" | "-h" => {
                eprintln!(
                    "Usage: cowrie-harness [--manifest <path>] [--err-codes <path>] [--oracles rust,py,wasm] [--witness-out <path>] [--verbose]"
                );
                return ExitCode::SUCCESS;
            }
            other if !other.starts_with('-') => {
                manifest_path = PathBuf::from(other);
            }
            other => {
                eprintln!("ERROR [cli]: unknown argument: {}", other);
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let abi = match AbiTable::load(&err_codes_path) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("ERROR loading err_codes.json ({}): {}", err_codes_path.display(), e);
            return ExitCode::from(2);
        }
    };

    let cases = match load_manifest_path(&manifest_path, &abi) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ERROR loading manifest {}: {}", manifest_path.display(), e);
            return ExitCode::from(2);
        }
    };

    let rust = RustOracle::new();
    let py = PythonOracle::new(&root);
    let wasm = WasmOracle::new(&root);

    eprintln!(
        "[oracles] rust={} | py={} | wasm={}",
        rust.detail(),
        py.detail(),
        wasm.detail()
    );

    let oracles: Vec<Box<dyn Oracle>> = vec![
        Box::new(rust),
        Box::new(py),
        Box::new(wasm),
    ];

    let opts = RunOptions {
        oracle_filter,
        verbose,
    };

    match run_cases(&cases, &oracles, &abi, &opts) {
        Ok(summary) => {
            let written_witness: Option<&Path> = if !summary.is_clean() {
                if let Some(parent) = witness_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                match std::fs::File::create(&witness_path) {
                    Ok(mut f) => {
                        if let Err(e) = write_witnesses(&mut f, &summary, &cases, &abi) {
                            eprintln!(
                                "ERROR writing witness file {}: {}",
                                witness_path.display(),
                                e
                            );
                        }
                        Some(witness_path.as_path())
                    }
                    Err(e) => {
                        eprintln!(
                            "ERROR creating witness file {}: {}",
                            witness_path.display(),
                            e
                        );
                        Some(witness_path.as_path())
                    }
                }
            } else {
                if witness_path.is_file() {
                    let _ = std::fs::remove_file(&witness_path);
                }
                None
            };

            let mut stdout = std::io::stdout().lock();
            if let Err(e) = print_table(&mut stdout, &summary, &abi, verbose, written_witness) {
                eprintln!("ERROR writing harness report: {}", e);
                return ExitCode::from(2);
            }
            if !summary.is_clean() {
                let mut stderr = std::io::stderr().lock();
                let _ = print_failures(&mut stderr, &summary, &abi, written_witness);
            }
            ExitCode::from(summary.exit_code() as u8)
        }
        Err(e) => {
            eprintln!("ERROR running harness: {}", e);
            ExitCode::from(2)
        }
    }
}
