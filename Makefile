CARGO_TARGET_DIR   ?= /tmp/cowrie-cargo-target
HARNESS_TARGET_DIR ?= harness/cowrie-harness/target
HARNESS_MANIFEST   ?= harness/cases
HARNESS_WITNESS    ?= harness/witnesses.jsonl
HARNESS_ORACLES    ?=
BUILD_DIR          ?= /tmp/cowrie-build
WHEEL_DIR          ?= /tmp/cowrie-dist
LLAMA_ROOT         ?= /home/omen/prism-llama.cpp
BUILD_PYTHON       ?= $(shell python3 -c 'import setuptools, wheel' 2>/dev/null && echo python3 || echo /usr/bin/python3)

.PHONY: build wasm formal formal-bend formal-lean test conformance connectors adversarial adversarial-legacy abi-check wheel dist adapter bench clean

build:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) cargo build --release
	@chmod 0700 $(CARGO_TARGET_DIR) 2>/dev/null || true
	@chmod 0755 $(CARGO_TARGET_DIR)/release/libcowrie_core.so $(CARGO_TARGET_DIR)/release/cowrie 2>/dev/null || true

wasm:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) RUSTFLAGS="-C strip=symbols" cargo build -p cowrie-core --target wasm32-unknown-unknown --release
	node wasm/test_wasm.mjs

connectors: build wasm adversarial-legacy
	COWRIE_LIB_PATH=$(CARGO_TARGET_DIR)/release/libcowrie_core.so python3 tests/test_ecosystem_connectors.py
	COWRIE_LIB_PATH=$(CARGO_TARGET_DIR)/release/libcowrie_core.so python3 adapters/lancedb/cookbook_lancedb_mcp.py
	node adapters/cloudflare-workers/test_worker.mjs

adversarial-legacy: build wasm
	COWRIE_LIB_PATH=$(CARGO_TARGET_DIR)/release/libcowrie_core.so python3 tests/test_adversarial_and_legacy.py
	node wasm/test_adversarial.mjs

kernel-build:
	bend formal/CowrieKernel.bend -o harness/kernel/cowrie_kernel_verified.mjs
	@sha256sum harness/kernel/cowrie_kernel_verified.mjs

kernel-verify:
	@python3 harness/kernel/verify_kernel.py

BEND_BIN ?= /home/omen/toolchains/bend-2.0.35/rel/bend/bin/bend

abi-check:
	python3 harness/check_err_codes.py

lint-invariants:
	python3 tests/test_invariants_lint.py

adversarial:
	CARGO_TARGET_DIR=$(HARNESS_TARGET_DIR) cargo build --release --manifest-path harness/cowrie-harness/Cargo.toml
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(HARNESS_TARGET_DIR)/release/cowrie-harness \
		--manifest $(HARNESS_MANIFEST) \
		--witness-out $(HARNESS_WITNESS) \
		$(if $(HARNESS_ORACLES),--oracles $(HARNESS_ORACLES),)

wheel: build
	mkdir -p $(WHEEL_DIR) $(BUILD_DIR)/pybuild
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(BUILD_PYTHON) setup.py egg_info --egg-base $(BUILD_DIR)/pybuild build --build-base $(BUILD_DIR)/pybuild bdist_wheel --dist-dir $(WHEEL_DIR) --bdist-dir $(BUILD_DIR)/bdist

dist: build
	rm -rf $(WHEEL_DIR) $(BUILD_DIR)/pybuild $(BUILD_DIR)/bdist
	mkdir -p $(WHEEL_DIR) $(BUILD_DIR)/pybuild
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) $(BUILD_PYTHON) setup.py egg_info --egg-base $(BUILD_DIR)/pybuild sdist --dist-dir $(WHEEL_DIR) build --build-base $(BUILD_DIR)/pybuild bdist_wheel --dist-dir $(WHEEL_DIR) --bdist-dir $(BUILD_DIR)/bdist

formal-bend: build wasm
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) COWRIE_LIB_PATH=$(CARGO_TARGET_DIR)/release/libcowrie_core.so python3 formal/verify_formal.py

formal-lean: formal-bend
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) python3 formal/lean/verify_lean.py

formal: formal-bend formal-lean

test:
	CARGO_TARGET_DIR=$(CARGO_TARGET_DIR) cargo test --release

conformance: build
	COWRIE_LIB_PATH=$(CARGO_TARGET_DIR)/release/libcowrie_core.so python3 python/cowrie/conformance.py

adapter: build
	mkdir -p $(BUILD_DIR)
	g++ -O3 -std=c++17 \
		-I$(LLAMA_ROOT)/include -I$(LLAMA_ROOT)/ggml/include \
		-Icrates/cowrie-core/include \
		adapters/llama-statepage/demo_qwen9b_statepage.cpp \
		-L$(LLAMA_ROOT)/build/bin -L$(CARGO_TARGET_DIR)/release \
		-Wl,-rpath,$(LLAMA_ROOT)/build/bin:$(CARGO_TARGET_DIR)/release \
		-lllama -lggml -lcowrie_core \
		-o $(BUILD_DIR)/demo_qwen9b_statepage

bench: build
	mkdir -p $(BUILD_DIR)
	g++ -O3 -std=c++17 \
		-I$(LLAMA_ROOT)/include -I$(LLAMA_ROOT)/ggml/include \
		-Icrates/cowrie-core/include \
		adapters/llama-statepage/bench_shani_kvquant.cpp \
		-L$(LLAMA_ROOT)/build/bin -L$(CARGO_TARGET_DIR)/release \
		-Wl,-rpath,$(LLAMA_ROOT)/build/bin:$(CARGO_TARGET_DIR)/release \
		-lllama -lggml -lcowrie_core \
		-o $(BUILD_DIR)/bench_shani_kvquant

clean:
	rm -rf $(CARGO_TARGET_DIR) $(BUILD_DIR)

# Manual / nightly fuzz smoke (NOT in PR gate); default 300s per target.
FUZZ_TIME    ?= 300
FUZZ_MAX_LEN ?= 65536
FUZZ_RSS_MB  ?= 512
FUZZ_TARGETS ?= frame shard statepage ivf

.PHONY: fuzz-smoke
fuzz-smoke:
	python3 fuzz/seed_corpus.py
	@set -e; for t in $(FUZZ_TARGETS); do \
		echo "=== FUZZ SMOKE: $$t (FUZZ_TIME=$(FUZZ_TIME)s, max_len=$(FUZZ_MAX_LEN)) ==="; \
		ASAN_OPTIONS="detect_odr_violation=0:quarantine_size_mb=16" \
		cargo +nightly fuzz run --fuzz-dir fuzz $$t fuzz/corpus/$$t -- \
			-max_total_time=$(FUZZ_TIME) \
			-max_len=$(FUZZ_MAX_LEN) \
			-rss_limit_mb=$(FUZZ_RSS_MB) \
			-timeout=2; \
	done
