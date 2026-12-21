#pragma once
// Thin C++17 StatePage Adapter connecting `llama.cpp` to Cowrie (`libcowrie_core` / `cowrie.h`).
// Provides verified split-precision hybrid SSM+KV `StatePage` atomic save & zero-copy `mmap` restore:
//   1. `save_llama_statepage` / `restore_llama_statepage`: fail-closed `cowrie_statepage_open_strict`
//      pinned to `(model_sha, doc_cid, runtime_id="llama.cpp", kv_quant, ssm_dtype)` with mandatory
//      4 MiB parallel SHA-NI Merkle verification and optional RFC 2104 `HMAC-SHA256`.
//   2. `LlamaPrefixStateCache`: thread-safe, portable (`<filesystem>`), LRU-bounded longest-prefix
//      StatePage cache with explicit multi-slot `seq_id` batching and `llama_memory_seq_rm` clearing.

#include "llama.h"
#include "cowrie.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace cowrie {

inline constexpr const char* LLAMA_CPP_RUNTIME_ID = "llama.cpp";
inline constexpr uint16_t    LLAMA_CPP_LAYOUT_VER = 1;
inline constexpr uint64_t    DEFAULT_MAX_CACHE_BYTES = 8ULL * 1024ULL * 1024ULL * 1024ULL; // 8 GiB

inline llama_context_params make_statepage_context_params(
    uint32_t n_ctx,
    uint8_t kv_quant = COWRIE_KV_FP16,
    uint32_t n_batch = 1024,
    uint32_t n_ubatch = 512
) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_batch;
    cp.n_ubatch = n_ubatch;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    switch (kv_quant) {
        case COWRIE_KV_Q4_0:
            cp.type_k = GGML_TYPE_Q4_0;
            cp.type_v = GGML_TYPE_Q4_0;
            break;
        case COWRIE_KV_Q8_0:
            cp.type_k = GGML_TYPE_Q8_0;
            cp.type_v = GGML_TYPE_Q8_0;
            break;
        default:
            cp.type_k = GGML_TYPE_F16;
            cp.type_v = GGML_TYPE_F16;
            break;
    }
    return cp;
}

inline std::string fingerprint_gguf_model(const std::string& gguf_path) {
    char hex[65] = {0};
    int rc = cowrie_model_fingerprint(gguf_path.c_str(), hex);
    if (rc != 0) {
        throw std::runtime_error(
            std::string("cowrie: model fingerprint failed (") + cowrie_err_name(rc) + "): " + gguf_path
        );
    }
    return std::string(hex, 64);
}

inline std::string sha256_bytes(const void* data, size_t len) {
    char hex[65] = {0};
    static const uint8_t dummy = 0;
    const uint8_t* ptr = (data && len > 0) ? static_cast<const uint8_t*>(data) : &dummy;
    cowrie_sha256_hex(ptr, len, hex);
    return std::string(hex, 64);
}

inline std::string sha256_string(const std::string& s) {
    return sha256_bytes(s.data(), s.size());
}

inline void ensure_private_dir_0700(const std::string& path) {
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
#ifndef _WIN32
    chmod(path.c_str(), 0700);
#endif
}

inline int save_llama_statepage(
    llama_context* ctx,
    llama_seq_id seq_id,
    const std::string& out_path,
    const std::string& model_sha,
    const std::string& doc_cid,
    uint32_t ctx_tokens,
    uint8_t kv_quant = COWRIE_KV_FP16,
    uint8_t ssm_dtype = COWRIE_SSM_FP16,
    size_t* out_state_bytes = nullptr
) {
    size_t sz = llama_state_seq_get_size(ctx, seq_id);
    if (sz == 0) return -1;
    std::vector<uint8_t> buf(sz);
    size_t got = llama_state_seq_get_data(ctx, buf.data(), sz, seq_id);
    if (got == 0) return -2;
    if (out_state_bytes) *out_state_bytes = got;
    return cowrie_statepage_save_ext(
        out_path.c_str(),
        model_sha.c_str(),
        doc_cid.c_str(),
        LLAMA_CPP_RUNTIME_ID,
        LLAMA_CPP_LAYOUT_VER,
        ctx_tokens,
        kv_quant,
        ssm_dtype,
        buf.data(),
        got
    );
}

inline int restore_llama_statepage(
    llama_context* ctx,
    llama_seq_id seq_id,
    const std::string& sp_path,
    const std::string& expected_model_sha,
    const std::string& expected_doc_cid,
    bool verify_hash = true,
    size_t* out_restored_bytes = nullptr,
    int expected_kv_quant = -1,
    int expected_ssm_dtype = -1
) {
    if (expected_model_sha.empty() || expected_doc_cid.empty() || !verify_hash) {
        return 27; // ERR_INVALID_CONTRACT (fail-closed C-ABI pins)
    }
    CowrieStatePageHandle* h = nullptr;
    int rc = cowrie_statepage_open_strict(
        sp_path.c_str(),
        expected_model_sha.c_str(),
        expected_doc_cid.c_str(),
        LLAMA_CPP_RUNTIME_ID,
        expected_kv_quant,
        expected_ssm_dtype,
        1,
        &h
    );
    if (rc != 0) return rc;

    if (llama_memory_t mem = llama_get_memory(ctx)) {
        llama_memory_seq_rm(mem, seq_id, -1, -1);
    }
    const uint8_t* ptr = cowrie_statepage_data(h);
    size_t len = cowrie_statepage_len(h);
    size_t loaded = llama_state_seq_set_data(ctx, ptr, len, seq_id);
    cowrie_statepage_close(h);
    if (loaded == 0) return -3;
    if (out_restored_bytes) *out_restored_bytes = loaded;
    return 0;
}

// =========================================================================
// LlamaPrefixStateCache — LRU-bounded longest-prefix StatePage cache
// =========================================================================

class LlamaPrefixStateCache {
public:
    LlamaPrefixStateCache(
        std::string cache_dir,
        std::string model_sha,
        uint32_t block_size = 16,
        uint8_t kv_quant = COWRIE_KV_FP16,
        uint8_t ssm_dtype = COWRIE_SSM_FP32,
        uint64_t max_cache_bytes = DEFAULT_MAX_CACHE_BYTES
    )
        : dir_(std::move(cache_dir)),
          model_sha_(std::move(model_sha)),
          block_size_(block_size ? block_size : 16),
          kv_quant_(kv_quant),
          ssm_dtype_(ssm_dtype),
          max_cache_bytes_(max_cache_bytes) {
        ensure_private_dir_0700(dir_);
    }

    static uint32_t aligned_prefix_tokens(size_t n_tokens, uint32_t block_size) {
        if (n_tokens <= 1 || block_size == 0) return 0;
        return static_cast<uint32_t>(((n_tokens - 1) / block_size) * block_size);
    }

    std::string prefix_cid(const llama_token* tokens, uint32_t n_tokens) const {
        return sha256_bytes(tokens, static_cast<size_t>(n_tokens) * sizeof(llama_token));
    }

    std::string shard_path(uint32_t n_tokens, const std::string& cid_hex) const {
        return dir_ + "/llama_" + std::to_string(n_tokens) + "_" + cid_hex.substr(0, 32) + ".state.cowrie";
    }

    std::vector<uint32_t> candidate_lengths(uint32_t max_tokens) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<uint32_t> out;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            std::string name = entry.path().filename().string();
            if (name.rfind("llama_", 0) != 0 || name.find(".state.cowrie") == std::string::npos) continue;
            size_t u2 = name.find('_', 6);
            if (u2 == std::string::npos || u2 <= 6) continue;
            uint32_t nt = static_cast<uint32_t>(std::strtoul(name.substr(6, u2 - 6).c_str(), nullptr, 10));
            if (nt > 0 && nt <= max_tokens && (nt % block_size_) == 0) {
                if (std::find(out.begin(), out.end(), nt) == out.end()) out.push_back(nt);
            }
        }
        std::sort(out.begin(), out.end(), std::greater<uint32_t>());
        return out;
    }

    /// Find and zero-copy restore the longest verified cached prefix (`< n_tokens`) into `ctx` slot `seq_id`.
    /// Returns number of restored prefix tokens (`0` on miss).
    uint32_t restore_longest_prefix(
        llama_context* ctx,
        llama_seq_id seq_id,
        const llama_token* tokens,
        size_t n_tokens,
        size_t* out_restored_bytes = nullptr
    ) const {
        uint32_t max_valid = aligned_prefix_tokens(n_tokens, block_size_);
        if (max_valid == 0) return 0;
        for (uint32_t nt : candidate_lengths(max_valid)) {
            std::string cid = prefix_cid(tokens, nt);
            std::string sp = shard_path(nt, cid);
            std::error_code ec;
            if (!std::filesystem::is_regular_file(sp, ec)) continue;
            int rc = restore_llama_statepage(
                ctx, seq_id, sp, model_sha_, cid, true, out_restored_bytes,
                static_cast<int>(kv_quant_), static_cast<int>(ssm_dtype_)
            );
            if (rc == 0) {
                std::filesystem::last_write_time(sp, std::filesystem::file_time_type::clock::now(), ec);
                return nt;
            }
        }
        return 0;
    }

    /// Evaluate `tokens[0..n_tokens)` on explicit `seq_id` using longest-prefix StatePage restore +
    /// suffix `llama_decode` + automatic saving and LRU eviction of newly computed block-aligned prefixes.
    int eval_with_prefix_cache(
        llama_context* ctx,
        llama_seq_id seq_id,
        const llama_token* tokens,
        size_t n_tokens,
        uint32_t n_batch = 512,
        uint32_t* out_matched_tokens = nullptr,
        size_t* out_state_bytes = nullptr
    ) const {
        if (!ctx || !tokens || n_tokens == 0) return -1;
        uint32_t matched = restore_longest_prefix(ctx, seq_id, tokens, n_tokens, out_state_bytes);
        if (out_matched_tokens) *out_matched_tokens = matched;

        uint32_t target_save = aligned_prefix_tokens(n_tokens, block_size_);
        bool want_save = (target_save > matched);
        if (want_save) {
            std::string scid = prefix_cid(tokens, target_save);
            std::error_code ec;
            if (std::filesystem::is_regular_file(shard_path(target_save, scid), ec)) want_save = false;
        }

        // Explicit `llama_batch_init` preserves `seq_id` and exact positions on multi-slot servers.
        auto decode_span = [&](size_t start_pos, size_t end_pos) -> int {
            size_t pos = start_pos;
            while (pos < end_pos) {
                uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(n_batch, end_pos - pos));
                llama_batch batch = llama_batch_init(static_cast<int32_t>(chunk), 0, 1);
                batch.n_tokens = static_cast<int32_t>(chunk);
                for (uint32_t i = 0; i < chunk; ++i) {
                    batch.token[i]     = tokens[pos + i];
                    batch.pos[i]       = static_cast<llama_pos>(pos + i);
                    batch.n_seq_id[i]  = 1;
                    batch.seq_id[i][0] = seq_id;
                    batch.logits[i]    = (pos + i + 1 == n_tokens) ? 1 : 0;
                }
                int drc = llama_decode(ctx, batch);
                llama_batch_free(batch);
                if (drc != 0) return -4;
                pos += chunk;
            }
            return 0;
        };

        if (want_save) {
            int rc = decode_span(matched, target_save);
            if (rc != 0) return rc;
            std::string scid = prefix_cid(tokens, target_save);
            size_t saved_b = 0;
            rc = save_llama_statepage(
                ctx, seq_id, shard_path(target_save, scid), model_sha_, scid,
                target_save, kv_quant_, ssm_dtype_, &saved_b
            );
            if (rc != 0) return rc;
            evict_lru_if_needed();
            if (out_state_bytes && *out_state_bytes == 0) *out_state_bytes = saved_b;
            return decode_span(target_save, n_tokens);
        }
        return decode_span(matched, n_tokens);
    }

private:
    void evict_lru_if_needed() const {
        if (max_cache_bytes_ == 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        struct Item {
            std::filesystem::file_time_type mtime;
            uint64_t size;
            std::filesystem::path path;
        };
        std::vector<Item> items;
        uint64_t total = 0;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            std::string name = entry.path().filename().string();
            if (name.rfind("llama_", 0) != 0 || name.find(".state.cowrie") == std::string::npos) continue;
            uint64_t sz = entry.file_size(ec);
            auto mt = entry.last_write_time(ec);
            total += sz;
            items.push_back(Item{mt, sz, entry.path()});
        }
        if (total <= max_cache_bytes_) return;
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            return a.mtime < b.mtime;
        });
        for (const auto& it : items) {
            if (total <= max_cache_bytes_) break;
            if (std::filesystem::remove(it.path, ec)) {
                total = (total >= it.size) ? (total - it.size) : 0;
            }
        }
    }

    std::string        dir_;
    std::string        model_sha_;
    uint32_t           block_size_;
    uint8_t            kv_quant_;
    uint8_t            ssm_dtype_;
    uint64_t           max_cache_bytes_;
    mutable std::mutex mu_;
};

} // namespace cowrie
