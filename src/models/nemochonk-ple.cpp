#include "nemochonk-ple.h"
#include "models.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-mmap.h"
#include "llama-model-loader.h"
#include "llama-tp.h"
#include "unicode.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

// Lightweight persistent worker pool for PLE prefill (0% CPU when idle during decode).
// Avoids OpenMP linkage/runtime changes on libllama and works identically on MinGW and ROCm Clang.
static int nc_ple_default_threads() {
    static const int n = []() {
        if (const char * env = getenv("LLAMA_PLE_THREADS")) {
            const int v = atoi(env);
            if (v >= 1 && v <= 64) {
                return v;
            }
        }
        const unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0) {
            return 4;
        }
        return (int) std::min<unsigned>(12u, std::max<unsigned>(1u, hw / 2u));
    }();
    return n;
}

class nc_ple_thread_pool {
public:
    explicit nc_ple_thread_pool(int n_threads) : max_threads(std::max(1, n_threads)) {
        const int n_workers = max_threads - 1;
        workers.reserve((size_t) n_workers);
        for (int i = 0; i < n_workers; ++i) {
            workers.emplace_back([this, i]() { worker_loop(i + 1); });
        }
    }

    ~nc_ple_thread_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++gen;
        }
        cv.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    void run(int n_tasks, const std::function<void(int, int)> & fn) {
        const int nth = std::min(std::max(1, n_tasks), max_threads);
        if (nth <= 1) {
            fn(0, 1);
            return;
        }
        // If another thread is already running a batch on the pool, run inline to avoid blocking/deadlock.
        bool expected = false;
        if (!busy.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
            fn(0, 1);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_fn = &fn;
            cur_nth = nth;
            remaining = nth - 1;
            ++gen;
        }
        cv.notify_all();
        std::exception_ptr ex0;
        try {
            fn(0, nth);
        } catch (...) {
            ex0 = std::current_exception();
        }
        {
            std::unique_lock<std::mutex> lk(mu);
            done_cv.wait(lk, [this]() { return remaining == 0; });
            cur_fn = nullptr;
            cur_nth = 1;
        }
        busy.store(false, std::memory_order_release);
        if (ex0) {
            std::rethrow_exception(ex0);
        }
    }

    int thread_count() const { return max_threads; }

private:
    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            const std::function<void(int, int)> * fn = nullptr;
            int nth = 1;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [this, seen_gen]() { return stop || gen != seen_gen; });
                if (stop) {
                    return;
                }
                seen_gen = gen;
                fn = cur_fn;
                nth = cur_nth;
            }
            if (fn && tid < nth) {
                try {
                    (*fn)(tid, nth);
                } catch (...) {
                    // swallow worker exception to prevent terminate; caller validates sizes/results
                }
                std::lock_guard<std::mutex> lk(mu);
                if (--remaining == 0) {
                    done_cv.notify_one();
                }
            }
        }
    }

    int max_threads = 1;
    std::atomic<bool> busy { false };
    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable done_cv;
    uint64_t gen = 0;
    bool stop = false;
    const std::function<void(int, int)> * cur_fn = nullptr;
    int cur_nth = 1;
    int remaining = 0;
    std::vector<std::thread> workers;
};

static nc_ple_thread_pool & nc_ple_pool() {
    static nc_ple_thread_pool pool(nc_ple_default_threads());
    return pool;
}

// Note: src/CMakeLists.txt builds models/*.cpp with UNITY_BUILD ON.
// Prefix all file-local helpers with `nc_ple_` to avoid unity-build symbol collisions.

static const std::vector<std::string> nc_ple_qwen35_regex = {
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+"
};

// Exact IEEE-style conversion for float8_e4m3fn (1 sign, 4 exp bias 7, 3 mantissa; 0x7F/0xFF = NaN).
float nemochonk_ple_fp8_e4m3fn_to_f32(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp  = (b >> 3) & 0x0Fu;
    const uint32_t man  = b & 0x07u;

    if (exp == 0x0Fu && man == 0x07u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    float val = 0.0f;
    if (exp == 0u) {
        // Subnormal: (man / 8) * 2^-6 = man * 2^-9
        val = std::ldexp((float) man, -9);
    } else {
        // Normal: (1 + man / 8) * 2^(exp - 7) = (8 + man) * 2^(exp - 10)
        val = std::ldexp((float) (8u + man), (int) exp - 10);
    }
    return sign ? -val : val;
}

static inline float nc_ple_bf16_round(float x) {
    return ggml_bf16_to_fp32(ggml_fp32_to_bf16(x));
}

static bool nc_ple_read_kv_u32(gguf_context * ctx, const char * key, uint32_t & out, bool required, std::string & err) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) {
        if (required) {
            err = std::string("missing GGUF key: ") + key;
            return false;
        }
        return true;
    }
    const gguf_type t = gguf_get_kv_type(ctx, idx);
    if (t == GGUF_TYPE_UINT32) {
        out = gguf_get_val_u32(ctx, idx);
    } else if (t == GGUF_TYPE_INT32) {
        const int32_t v = gguf_get_val_i32(ctx, idx);
        if (v < 0) {
            err = std::string("negative value for GGUF key: ") + key;
            return false;
        }
        out = (uint32_t) v;
    } else {
        err = std::string("unexpected GGUF type for key: ") + key;
        return false;
    }
    return true;
}

static bool nc_ple_read_kv_u64(gguf_context * ctx, const char * key, uint64_t & out, bool required, std::string & err) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) {
        if (required) {
            err = std::string("missing GGUF key: ") + key;
            return false;
        }
        return true;
    }
    const gguf_type t = gguf_get_kv_type(ctx, idx);
    if (t == GGUF_TYPE_UINT64) {
        out = gguf_get_val_u64(ctx, idx);
    } else if (t == GGUF_TYPE_INT64) {
        out = (uint64_t) gguf_get_val_i64(ctx, idx);
    } else if (t == GGUF_TYPE_UINT32) {
        out = (uint64_t) gguf_get_val_u32(ctx, idx);
    } else {
        err = std::string("unexpected GGUF type for key: ") + key;
        return false;
    }
    return true;
}

static bool nc_ple_read_kv_bool(gguf_context * ctx, const char * key, bool & out, bool required, std::string & err) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) {
        if (required) {
            err = std::string("missing GGUF key: ") + key;
            return false;
        }
        return true;
    }
    if (gguf_get_kv_type(ctx, idx) != GGUF_TYPE_BOOL) {
        err = std::string("expected bool for GGUF key: ") + key;
        return false;
    }
    out = gguf_get_val_bool(ctx, idx);
    return true;
}

static bool nc_ple_read_kv_f32(gguf_context * ctx, const char * key, float & out, bool required, bool * found, std::string & err) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) {
        if (found) {
            *found = false;
        }
        if (required) {
            err = std::string("missing GGUF key: ") + key;
            return false;
        }
        return true;
    }
    if (gguf_get_kv_type(ctx, idx) != GGUF_TYPE_FLOAT32) {
        err = std::string("expected float32 for GGUF key: ") + key;
        return false;
    }
    out = gguf_get_val_f32(ctx, idx);
    if (found) {
        *found = true;
    }
    return true;
}

static bool nc_ple_read_kv_u32_arr(gguf_context * ctx, const char * key, std::vector<int32_t> & out, bool required, std::string & err) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) {
        if (required) {
            err = std::string("missing GGUF array key: ") + key;
            return false;
        }
        return true;
    }
    if (gguf_get_kv_type(ctx, idx) != GGUF_TYPE_ARRAY) {
        err = std::string("expected array for GGUF key: ") + key;
        return false;
    }
    const size_t n = gguf_get_arr_n(ctx, idx);
    const gguf_type et = gguf_get_arr_type(ctx, idx);
    out.resize(n);
    if (et == GGUF_TYPE_UINT32) {
        const uint32_t * p = (const uint32_t *) gguf_get_arr_data(ctx, idx);
        for (size_t i = 0; i < n; ++i) out[i] = (int32_t) p[i];
    } else if (et == GGUF_TYPE_INT32) {
        const int32_t * p = (const int32_t *) gguf_get_arr_data(ctx, idx);
        for (size_t i = 0; i < n; ++i) out[i] = p[i];
    } else {
        err = std::string("expected int32/uint32 array for GGUF key: ") + key;
        return false;
    }
    return true;
}

static bool nc_ple_read_kv_u64_arr(gguf_context * ctx, const char * key, std::vector<int64_t> & out, bool required, std::string & err) {
    const int64_t idx = gguf_find_key(ctx, key);
    if (idx < 0) {
        if (required) {
            err = std::string("missing GGUF array key: ") + key;
            return false;
        }
        return true;
    }
    if (gguf_get_kv_type(ctx, idx) != GGUF_TYPE_ARRAY) {
        err = std::string("expected array for GGUF key: ") + key;
        return false;
    }
    const size_t n = gguf_get_arr_n(ctx, idx);
    const gguf_type et = gguf_get_arr_type(ctx, idx);
    out.resize(n);
    if (et == GGUF_TYPE_UINT64) {
        const uint64_t * p = (const uint64_t *) gguf_get_arr_data(ctx, idx);
        for (size_t i = 0; i < n; ++i) out[i] = (int64_t) p[i];
    } else if (et == GGUF_TYPE_INT64) {
        const int64_t * p = (const int64_t *) gguf_get_arr_data(ctx, idx);
        for (size_t i = 0; i < n; ++i) out[i] = p[i];
    } else {
        err = std::string("expected int64/uint64 array for GGUF key: ") + key;
        return false;
    }
    return true;
}

static bool nc_ple_parse_config(gguf_context * ctx, nemochonk_ple_config & cfg, std::string & err) {
    const int64_t type_idx = gguf_find_key(ctx, "adapter.type");
    if (type_idx < 0 || strcmp(gguf_get_val_str(ctx, type_idx), "nemochonk_ple") != 0) {
        err = "adapter GGUF is missing adapter.type = \"nemochonk_ple\"";
        return false;
    }

    if (!nc_ple_read_kv_u32_arr(ctx, "nemochonk_ple.injection_layers", cfg.injection_layers, true, err)) return false;
    if (!nc_ple_read_kv_u32_arr(ctx, "nemochonk_ple.nemo_injection_layers", cfg.nemo_injection_layers, false, err)) return false;

    uint32_t d_model = 0, d_mem = 0, num_streams = 0, num_branches = 0, conv_k = 0;
    uint32_t head_dim = 0, ngram_heads = 0, eos_id = 0, tekken_off = 1000;
    if (!nc_ple_read_kv_u32(ctx, "nemochonk_ple.d_model", d_model, true, err)) return false;
    if (!nc_ple_read_kv_u32(ctx, "nemochonk_ple.d_mem", d_mem, true, err)) return false;
    if (!nc_ple_read_kv_u32(ctx, "nemochonk_ple.num_streams", num_streams, true, err)) return false;
    if (!nc_ple_read_kv_u32(ctx, "nemochonk_ple.num_branches", num_branches, true, err)) return false;
    if (!nc_ple_read_kv_u32(ctx, "nemochonk_ple.conv_kernel_size", conv_k, true, err)) return false;
    if (!nc_ple_read_kv_u32(ctx, "nemochonk_ple.ple_head_dim", head_dim, true, err)) return false;
    if (!nc_ple_read_kv_u32(ctx, "nemochonk_ple.ple_ngram_heads", ngram_heads, true, err)) return false;
    if (!nc_ple_read_kv_u32(ctx, "nemochonk_ple.ple_eos_token_id", eos_id, true, err)) return false;
    if (!nc_ple_read_kv_u32(ctx, "nemochonk_ple.tekken_special_offset", tekken_off, false, err)) return false;
    if (!nc_ple_read_kv_bool(ctx, "nemochonk_ple.mask_special_tokens", cfg.mask_special_tokens, false, err)) return false;
    if (!nc_ple_read_kv_u64(ctx, "nemochonk_ple.ple_num_rows", cfg.ple_num_rows, true, err)) return false;

    if (!nc_ple_read_kv_f32(ctx, "nemochonk_ple.rms_eps", cfg.rms_eps, false, nullptr, err)) return false;
    if (!nc_ple_read_kv_f32(ctx, "nemochonk_ple.conv_residual_scale", cfg.conv_residual_scale, false, nullptr, err)) return false;
    if (!nc_ple_read_kv_f32(ctx, "nemochonk_ple.ple_weight_scale", cfg.ple_weight_scale, false, &cfg.has_weight_scale, err)) return false;

    std::vector<int64_t> mults;
    if (!nc_ple_read_kv_u64_arr(ctx, "nemochonk_ple.ple_layer_multipliers", mults, true, err)) return false;
    if (mults.size() != 3) {
        err = "nemochonk_ple.ple_layer_multipliers must have 3 elements";
        return false;
    }
    cfg.layer_multipliers = { mults[0], mults[1], mults[2] };

    if (!nc_ple_read_kv_u64_arr(ctx, "nemochonk_ple.ple_head_vocab_sizes", cfg.head_vocab_sizes, true, err)) return false;
    if (!nc_ple_read_kv_u64_arr(ctx, "nemochonk_ple.ple_head_offsets", cfg.head_offsets, true, err)) return false;

    cfg.d_model            = (int32_t) d_model;
    cfg.d_mem              = (int32_t) d_mem;
    cfg.num_streams        = (int32_t) num_streams;
    cfg.num_branches       = (int32_t) num_branches;
    cfg.conv_kernel_size   = (int32_t) conv_k;
    cfg.ple_head_dim       = (int32_t) head_dim;
    cfg.ple_ngram_heads    = (int32_t) ngram_heads;
    cfg.ple_eos_token_id   = (int64_t) eos_id;
    cfg.tekken_special_off = tekken_off;

    if (cfg.injection_layers.empty() || cfg.d_model <= 0 || cfg.d_mem <= 0 ||
            cfg.num_streams < 2 || cfg.num_streams > 8 || cfg.num_branches <= 0 ||
            cfg.conv_kernel_size < 2 || cfg.ple_head_dim <= 0 || cfg.ple_ngram_heads <= 0 ||
            cfg.ple_ngram_heads % 2 != 0 ||
            cfg.ple_head_dim * cfg.ple_ngram_heads != cfg.d_mem ||
            (int32_t) cfg.head_vocab_sizes.size() != cfg.ple_ngram_heads ||
            (int32_t) cfg.head_offsets.size() != cfg.ple_ngram_heads) {
        err = "invalid nemochonk_ple geometry or hash metadata";
        return false;
    }
    return true;
}

static bool nc_ple_load_vocab(const std::string & adapter_gguf_path, nemochonk_ple_aligner & aligner, std::string & err) {
    try {
        std::vector<std::string> splits;
        llama_model_loader ml(
                /* metadata */ nullptr,
                /* set_tensor_data */ nullptr,
                /* set_tensor_data_ud */ nullptr,
                adapter_gguf_path,
                splits,
                /* file */ nullptr,
                LLAMA_LOAD_MODE_NONE,
                /* check_tensors */ false,
                /* no_alloc */ true,
                /* load_mtp */ false,
                /* kv_overrides */ nullptr,
                /* buft_overrides */ nullptr);
        auto vocab = std::make_shared<llama_vocab>();
        vocab->load(ml, ml.llm_kv);
        const uint32_t n_tok = vocab->n_tokens();
        aligner.qwen_id_byte_len.resize(n_tok, 0);
        for (uint32_t id = 0; id < n_tok; ++id) {
            aligner.qwen_id_byte_len[id] = (uint32_t) vocab->token_to_piece((llama_token) id).size();
        }
        aligner.qwen_vocab = std::move(vocab);
        aligner.heads_per_ngram = aligner.cfg.ple_ngram_heads / 2;
    } catch (const std::exception & e) {
        err = std::string("failed to load embedded Qwen4 vocab from adapter GGUF: ") + e.what();
        return false;
    }
    return true;
}

//
// nemochonk_ple_table
//

bool nemochonk_ple_table::load(
        const std::string & table_path,
        const nemochonk_ple_config & cfg,
        float weight_scale_override,
        std::string & err) {
    path        = table_path;
    d_head      = cfg.ple_head_dim;
    ngram_heads = cfg.ple_ngram_heads;
    d_mem       = cfg.d_mem;

    uint64_t min_rows = 0;
    for (int32_t h = 0; h < ngram_heads; ++h) {
        min_rows = std::max(min_rows, (uint64_t) (cfg.head_offsets[h] + cfg.head_vocab_sizes[h]));
    }

    try {
        file = std::make_unique<llama_file>(table_path.c_str(), "rb", false);
    } catch (const std::exception & e) {
        err = std::string("failed to open PLE table '") + table_path + "': " + e.what();
        return false;
    }
    if (file->size() < 4) {
        err = "PLE table file is too small: " + table_path;
        return false;
    }

    char magic[4] = {};
    file->seek(0, SEEK_SET);
    file->read_raw(magic, 4);
    file->seek(0, SEEK_SET);

    is_gguf = (memcmp(magic, "GGUF", 4) == 0);

    if (is_gguf) {
        ggml_context * meta_ctx = nullptr;
        gguf_init_params params = { /* no_alloc = */ true, /* ctx = */ &meta_ctx };
        gguf_context_ptr gguf_ctx { gguf_init_from_file(table_path.c_str(), params) };
        ggml_context_ptr ctx_guard { meta_ctx };
        if (!gguf_ctx || !meta_ctx) {
            err = "failed to parse GGUF PLE table: " + table_path;
            return false;
        }
        const int64_t tid = gguf_find_tensor(gguf_ctx.get(), "per_layer_token_embd.weight");
        if (tid < 0) {
            err = "GGUF PLE table missing tensor 'per_layer_token_embd.weight': " + table_path;
            return false;
        }
        const ggml_tensor * t = ggml_get_tensor(meta_ctx, "per_layer_token_embd.weight");
        if (!t || t->ne[0] != d_head || (uint64_t) t->ne[1] < min_rows) {
            err = format("GGUF PLE tensor shape mismatch: got [%lld, %lld], need [%d, >=%llu]",
                    t ? (long long) t->ne[0] : -1, t ? (long long) t->ne[1] : -1,
                    d_head, (unsigned long long) min_rows);
            return false;
        }
        num_rows   = (uint64_t) t->ne[1];
        table_type = t->type;
        row_bytes  = ggml_row_size(table_type, d_head);
        data_offs  = gguf_get_data_offset(gguf_ctx.get()) + gguf_get_tensor_offset(gguf_ctx.get(), tid);
        if (table_type != GGML_TYPE_F32) {
            to_float = ggml_get_type_traits(table_type)->to_float;
            if (!to_float) {
                err = std::string("unsupported GGUF PLE tensor type: ") + ggml_type_name(table_type);
                return false;
            }
        }
        if (data_offs + num_rows * row_bytes > file->size()) {
            err = "GGUF PLE tensor extends past end of file: " + table_path;
            return false;
        }
        has_weight_scale = false;
        weight_scale     = 1.0f;
    } else {
        const size_t expected_min = (size_t) min_rows * (size_t) d_head;
        if (file->size() < expected_min) {
            err = format("flat FP8 PLE table too small: %zu bytes < minimum %zu bytes (%llu x %d)",
                    file->size(), expected_min, (unsigned long long) min_rows, d_head);
            return false;
        }
        num_rows   = file->size() / (size_t) d_head;
        table_type = GGML_TYPE_COUNT; // raw float8_e4m3fn
        row_bytes  = (size_t) d_head;
        data_offs  = 0;

        if (weight_scale_override > 0.0f) {
            weight_scale     = weight_scale_override;
            has_weight_scale = true;
        } else if (cfg.has_weight_scale) {
            weight_scale     = cfg.ple_weight_scale;
            has_weight_scale = true;
        } else {
            weight_scale     = 1.0f;
            has_weight_scale = false;
            LLAMA_LOG_WARN("%s: no FP8 weight_scale provided for flat PLE table '%s'; using 1.0 (pass --ple-weight-scale or convert with --ple-meta)\n",
                    __func__, table_path.c_str());
        }

        // Build exact BF16-rounded LUT matching PyTorch `raw.view(float8_e4m3fn).to(bfloat16) * scale.to(bfloat16)`
        const float scale_bf16 = has_weight_scale ? nc_ple_bf16_round(weight_scale) : 1.0f;
        for (int b = 0; b < 256; ++b) {
            const float v_f32  = nemochonk_ple_fp8_e4m3fn_to_f32((uint8_t) b);
            const float v_bf16 = nc_ple_bf16_round(v_f32);
            fp8_lut[b] = has_weight_scale ? nc_ple_bf16_round(v_bf16 * scale_bf16) : v_bf16;
        }
    }

    try {
        const size_t total_bytes = num_rows * row_bytes;
        const llama_mmap::ranges lazy_r = { { data_offs, data_offs + total_bytes } };
        mapping = std::make_unique<llama_mmap>(file.get(), /* prefetch = */ 0, /* numa = */ false, lazy_r);
    } catch (const std::exception & e) {
        err = std::string("failed to mmap PLE table '") + table_path + "': " + e.what();
        return false;
    }

#if defined(__linux__)
    {
        const char * env = getenv("LLAMA_PLE_RAM");
        env = env && *env ? env : nullptr;
        const size_t table_bytes = num_rows * row_bytes;
        const size_t room = llama_host_room_bytes();
        const size_t margin = (size_t) 4096 << 20;
        const bool fits = room != SIZE_MAX && table_bytes + margin <= room;
        const bool pin_ram = env ? (atoi(env) != 0) : fits;
        if (pin_ram) {
            const int64_t t0 = ggml_time_us();
            const size_t got = mapping->make_resident(file.get(), data_offs, data_offs + table_bytes, 8);
            const double sec = (ggml_time_us() - t0) / 1e6;
            LLAMA_LOG_INFO("%s: PLE table resident in RAM: %.0f MiB in %.1f s\n",
                    __func__, got / (1024.0 * 1024.0), sec);
        }
    }
#endif

    LLAMA_LOG_INFO("%s: loaded %s PLE table '%s' (%llu x %d, %s, weight_scale=%.6g)\n",
            __func__, is_gguf ? "GGUF" : "FP8", table_path.c_str(),
            (unsigned long long) num_rows, d_head,
            is_gguf ? ggml_type_name(table_type) : "float8_e4m3fn",
            has_weight_scale ? weight_scale : 1.0f);
    return true;
}

void nemochonk_ple_table::gather_row(int64_t row_id, float * dst) const {
    GGML_ASSERT(row_id >= 0 && (uint64_t) row_id < num_rows);
    const uint8_t * base = (const uint8_t *) mapping->addr() + data_offs + (size_t) row_id * row_bytes;
    if (!is_gguf) {
        for (int32_t i = 0; i < d_head; ++i) {
            dst[i] = fp8_lut[base[i]];
        }
    } else if (table_type == GGML_TYPE_F32) {
        memcpy(dst, base, (size_t) d_head * sizeof(float));
    } else {
        to_float(base, dst, d_head);
    }
}

void nemochonk_ple_table::gather_token(const int64_t * row_ids, int32_t n_heads, float * dst_d_mem) const {
    GGML_ASSERT(n_heads == ngram_heads);
    const uint8_t * table_base = (const uint8_t *) mapping->addr() + data_offs;
    constexpr int32_t kPrefetch = 8;
    for (int32_t h = 0; h < n_heads; ++h) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__GNUC__)
        if (h + kPrefetch < n_heads) {
            const int64_t pf_row = row_ids[h + kPrefetch];
            if (pf_row >= 0 && (uint64_t) pf_row < num_rows) {
                __builtin_prefetch(table_base + (size_t) pf_row * row_bytes, 0, 1);
            }
        }
#endif
        gather_row(row_ids[h], dst_d_mem + (size_t) h * (size_t) d_head);
    }
}

void nemochonk_ple_table::gather_batch(const int64_t * row_ids_flat, int64_t n_toks, int32_t n_heads, float * dst_flat) const {
    GGML_ASSERT(n_heads == ngram_heads);
    const uint8_t * table_base = (const uint8_t *) mapping->addr() + data_offs;
    const int64_t total_rows = n_toks * (int64_t) n_heads;
    const size_t dh = (size_t) d_head;
    const size_t rb = row_bytes;
    constexpr int64_t kPrefetch = 8;
    constexpr size_t kCacheSlots = 256;

    auto run_range = [&](int64_t r_begin, int64_t r_end) {
        struct cache_slot {
            int64_t row_id;
            const float * ptr;
        };
        cache_slot cache[kCacheSlots];
        for (size_t s = 0; s < kCacheSlots; ++s) {
            cache[s].row_id = -1;
            cache[s].ptr = nullptr;
        }
        const bool use_cache = (r_end - r_begin) >= 16;

        for (int64_t i = r_begin; i < r_end; ++i) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__GNUC__)
            if (i + kPrefetch < r_end) {
                const int64_t pf_row = row_ids_flat[i + kPrefetch];
                if (pf_row >= 0 && (uint64_t) pf_row < num_rows) {
                    __builtin_prefetch(table_base + (size_t) pf_row * rb, 0, 1);
                }
            }
#endif
            const int64_t row_id = row_ids_flat[i];
            float * dst = dst_flat + (size_t) i * dh;
            if (row_id < 0) {
                memset(dst, 0, dh * sizeof(float));
                continue;
            }
            if (use_cache) {
                const size_t slot = ((uint64_t) row_id * 2654435761u) & (kCacheSlots - 1);
                if (cache[slot].row_id == row_id && cache[slot].ptr != nullptr) {
                    memcpy(dst, cache[slot].ptr, dh * sizeof(float));
                    continue;
                }
                gather_row(row_id, dst);
                cache[slot] = { row_id, dst };
            } else {
                gather_row(row_id, dst);
            }
        }
    };

    if (n_toks >= 32 && nc_ple_default_threads() > 1) {
        nc_ple_pool().run((int) std::min<int64_t>(n_toks / 8, nc_ple_default_threads()), [&](int tid, int nth) {
            const int64_t r0 = (total_rows * tid) / nth;
            const int64_t r1 = (total_rows * (tid + 1)) / nth;
            if (r0 < r1) {
                run_range(r0, r1);
            }
        });
        return;
    }
    run_range(0, total_rows);
}

//
// nemochonk_ple_aligner
//

size_t nemochonk_ple_aligner::trim_incomplete_utf8(const char * data, size_t len) {
    if (len == 0) {
        return 0;
    }
    size_t pos = len - 1;
    size_t back = 0;
    while (((uint8_t) data[pos] & 0xC0u) == 0x80u && back < 3) {
        if (pos == 0) {
            return 0; // stray continuation byte at start
        }
        --pos;
        ++back;
    }
    const uint8_t lead = (uint8_t) data[pos];
    size_t need = 1;
    if (lead < 0x80u) {
        need = 1;
    } else if ((lead & 0xE0u) == 0xC0u) {
        need = 2;
    } else if ((lead & 0xF0u) == 0xE0u) {
        need = 3;
    } else if ((lead & 0xF8u) == 0xF0u) {
        need = 4;
    } else {
        // invalid lead/continuation byte; trim it out
        return pos;
    }
    return (len - pos < need) ? pos : len;
}

bool nemochonk_ple_aligner::is_special_tekken(const llama_vocab & tekken_vocab, llama_token tok) const {
    if (tok < 0 || (uint32_t) tok >= tekken_vocab.n_tokens()) {
        return true;
    }
    if (!tekken_vocab.is_normal(tok)) {
        return true;
    }
    if (cfg.tekken_special_off > 0 && tekken_vocab.n_tokens() > cfg.tekken_special_off &&
            (uint32_t) tok < cfg.tekken_special_off) {
        return true;
    }
    return false;
}

std::string nemochonk_ple_aligner::tekken_token_bytes(const llama_vocab & tekken_vocab, llama_token tok) const {
    if (tok < 0 || (uint32_t) tok >= tekken_vocab.n_tokens()) {
        return {};
    }
    char stack_buf[256];
    int32_t n = tekken_vocab.token_to_piece(tok, stack_buf, (int32_t) sizeof(stack_buf), 0, /* special = */ false);
    if (n >= 0) {
        return std::string(stack_buf, (size_t) n);
    }
    std::string out((size_t) (-n), '\0');
    const int32_t n2 = tekken_vocab.token_to_piece(tok, &out[0], -n, 0, /* special = */ false);
    if (n2 < 0) {
        return {};
    }
    out.resize((size_t) n2);
    return out;
}

void nemochonk_ple_aligner::qwen_tokenize(const std::string & text, std::vector<llama_token> & out) const {
    out.clear();
    if (text.empty()) {
        return;
    }
    out = qwen_vocab->tokenize(text, /* add_special = */ false, /* parse_special = */ true);
}

void nemochonk_ple_aligner::hash_trigram(const std::array<int64_t, 3> & tri, int64_t * out_rows) const {
    const uint64_t p0 = (uint64_t) tri[2] * (uint64_t) cfg.layer_multipliers[0];
    const uint64_t p1 = (uint64_t) tri[1] * (uint64_t) cfg.layer_multipliers[1];
    const uint64_t p2 = (uint64_t) tri[0] * (uint64_t) cfg.layer_multipliers[2];

    const int64_t mixed_bi  = (int64_t) (p0 ^ p1);
    const int64_t mixed_tri = (int64_t) (p0 ^ p1 ^ p2);

    for (int32_t h = 0; h < heads_per_ngram; ++h) {
        out_rows[h] = py_remainder(mixed_bi, cfg.head_vocab_sizes[h]) + cfg.head_offsets[h];
    }
    for (int32_t h = heads_per_ngram; h < cfg.ple_ngram_heads; ++h) {
        out_rows[h] = py_remainder(mixed_tri, cfg.head_vocab_sizes[h]) + cfg.head_offsets[h];
    }
}

static inline bool nc_ple_is_safe_next_byte(uint8_t b) {
    // Matches causal_dual_tokenizer.py: (32, 9, 10, 13, 46, 44, 59, 58, 33, 63, 41, 93, 125)
    switch (b) {
        case ' ': case '\t': case '\n': case '\r':
        case '.': case ',':  case ';':  case ':':
        case '!': case '?':  case ')':  case ']': case '}':
            return true;
        default:
            return false;
    }
}

static inline bool nc_ple_is_unsafe_prev_byte(uint8_t b) {
    // Matches causal_dual_tokenizer.py: (32, 9, 10, 13, 39)
    return b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\'';
}

void nemochonk_ple_aligner::align_segment_prefill(
        const llama_vocab & tekken_vocab,
        const llama_token * toks,
        int64_t             n_toks,
        const std::string & prefix_bytes,
        std::array<int64_t, 3> * out_trigrams) const {
    const int64_t eos = cfg.ple_eos_token_id;
    const std::array<int64_t, 3> eos_tri = { eos, eos, eos };

    std::string seg;
    std::vector<size_t> t_ends;
    std::vector<llama_token> q_full_ids;
    std::vector<size_t> q_full_ends;
    std::vector<size_t> chunk_starts;
    std::vector<int64_t> fallbacks;

    auto flush_run = [&](int64_t out_start, int64_t count, const std::string & run_bytes, const std::vector<size_t> & run_ends) {
        if (count <= 0) {
            return;
        }
        if (run_bytes.empty()) {
            for (int64_t k = 0; k < count; ++k) {
                out_trigrams[out_start + k] = eos_tri;
            }
            return;
        }

        // Split run into Qwen pre-tokenizer chunks (fast path anchors & rolling-tail boundaries)
        chunk_starts.clear();
        bool split_ok = true;
        try {
            const auto chunks = unicode_regex_split(run_bytes, nc_ple_qwen35_regex, /* byte_encode = */ false);
            size_t cb = 0;
            chunk_starts.reserve(chunks.size());
            for (const auto & ch : chunks) {
                chunk_starts.push_back(cb);
                cb += ch.size();
            }
        } catch (const std::exception &) {
            split_ok = false;
        }

        q_full_ids.clear();
        q_full_ends.clear();
        if (split_ok) {
            // Parallel chunk-aligned BPE when no '<' special-token starter exists (100% bit-exact since merges never cross regex chunks)
            const bool can_parallel_bpe = (chunk_starts.size() >= 64 && nc_ple_default_threads() > 1 && run_bytes.find('<') == std::string::npos);
            if (can_parallel_bpe) {
                const size_t nc = chunk_starts.size();
                const int n_thr = std::min<int>(nc_ple_default_threads(), (int) (nc / 16));
                std::vector<std::vector<llama_token>> part_ids((size_t) std::max(1, n_thr));
                nc_ple_pool().run(n_thr, [&](int tid, int nth) {
                    const size_t c0 = (nc * (size_t) tid) / (size_t) nth;
                    const size_t c1 = (nc * (size_t) (tid + 1)) / (size_t) nth;
                    if (c0 < c1) {
                        const size_t b0 = chunk_starts[c0];
                        const size_t b1 = (c1 < nc) ? chunk_starts[c1] : run_bytes.size();
                        part_ids[(size_t) tid] = qwen_vocab->tokenize(run_bytes.substr(b0, b1 - b0), false, false);
                    }
                });
                size_t total_q = 0;
                for (const auto & v : part_ids) total_q += v.size();
                q_full_ids.reserve(total_q);
                for (const auto & v : part_ids) {
                    q_full_ids.insert(q_full_ids.end(), v.begin(), v.end());
                }
            } else {
                qwen_tokenize(run_bytes, q_full_ids);
            }
            size_t qpos = 0;
            q_full_ends.reserve(q_full_ids.size());
            for (size_t qi = 0; qi < q_full_ids.size(); ++qi) {
                const int32_t qid = (int32_t) q_full_ids[qi];
                if (qid >= 0 && (size_t) qid < qwen_id_byte_len.size()) {
                    qpos += qwen_id_byte_len[(size_t) qid];
                }
                q_full_ends.push_back(qpos);
            }
            if (qpos != run_bytes.size()) {
                // Rare special-token parse edge case or invalid UTF-8: fall back cleanly per position
                q_full_ends.clear();
            }
        }

        // Zero-allocation O(1) monotonic two-pointer scan over sorted chunk_starts[1..] and q_full_ends
        fallbacks.clear();
        const size_t nc = chunk_starts.size();
        const size_t nq = q_full_ends.size();
        size_t ci = 1; // chunk_starts[ci] is the end of chunk (ci - 1); final end is run_bytes.size()
        size_t qi = 0;

        for (int64_t k = 0; k < count; ++k) {
            const size_t bi = run_ends[(size_t) k];
            bool fast_ok = false;
            size_t q_idx = 0;

            if (split_ok && nq > 0) {
                while (ci < nc && chunk_starts[ci] < bi) ++ci;
                const bool at_chunk_end = (bi == run_bytes.size()) || (ci < nc && chunk_starts[ci] == bi);
                if (at_chunk_end) {
                    while (qi < nq && q_full_ends[qi] < bi) ++qi;
                    if (qi < nq && q_full_ends[qi] == bi) {
                        if (bi == run_bytes.size()) {
                            fast_ok = true;
                            q_idx = qi;
                        } else if (bi > 0) {
                            const uint8_t prev_b = (uint8_t) run_bytes[bi - 1];
                            const uint8_t next_b = (uint8_t) run_bytes[bi];
                            if (!nc_ple_is_unsafe_prev_byte(prev_b) && nc_ple_is_safe_next_byte(next_b)) {
                                fast_ok = true;
                                q_idx = qi;
                            }
                        }
                    }
                }
            }

            if (fast_ok) {
                const int64_t q0 = (int64_t) q_full_ids[q_idx];
                const int64_t q1 = q_idx >= 1 ? (int64_t) q_full_ids[q_idx - 1] : eos;
                const int64_t q2 = q_idx >= 2 ? (int64_t) q_full_ids[q_idx - 2] : eos;
                out_trigrams[out_start + k] = { q2, q1, q0 };
            } else {
                fallbacks.push_back(k);
            }
        }

        const int64_t n_fb = (int64_t) fallbacks.size();
        auto resolve_fb = [&](int64_t fi, std::vector<llama_token> & sub_ids) {
            const int64_t k = fallbacks[(size_t) fi];
            const size_t bi = run_ends[(size_t) k];
            const size_t eff_bi = trim_incomplete_utf8(run_bytes.data(), bi);
            if (eff_bi == 0) {
                out_trigrams[out_start + k] = eos_tri;
                return;
            }
            if (!split_ok || chunk_starts.empty()) {
                qwen_tokenize(run_bytes.substr(0, eff_bi), sub_ids);
            } else {
                auto it_lb = std::lower_bound(chunk_starts.begin(), chunk_starts.end(), eff_bi);
                const int64_t k_chunk = std::max<int64_t>(0, (int64_t) (it_lb - chunk_starts.begin()) - 1);
                int64_t anchor = std::max<int64_t>(0, k_chunk - 6);
                qwen_tokenize(run_bytes.substr(chunk_starts[(size_t) anchor], eff_bi - chunk_starts[(size_t) anchor]), sub_ids);
                while (sub_ids.size() < 3 && anchor > 0) {
                    anchor = std::max<int64_t>(0, anchor - 6);
                    qwen_tokenize(run_bytes.substr(chunk_starts[(size_t) anchor], eff_bi - chunk_starts[(size_t) anchor]), sub_ids);
                }
            }
            const size_t ns = sub_ids.size();
            const int64_t q0 = ns >= 1 ? (int64_t) sub_ids[ns - 1] : eos;
            const int64_t q1 = ns >= 2 ? (int64_t) sub_ids[ns - 2] : eos;
            const int64_t q2 = ns >= 3 ? (int64_t) sub_ids[ns - 3] : eos;
            out_trigrams[out_start + k] = { q2, q1, q0 };
        };

        if (n_fb >= 8 && nc_ple_default_threads() > 1) {
            std::atomic<int64_t> next_fi { 0 };
            nc_ple_pool().run((int) std::min<int64_t>(n_fb / 2, nc_ple_default_threads()), [&](int, int) {
                std::vector<llama_token> local_sub;
                for (;;) {
                    const int64_t fi0 = next_fi.fetch_add(4, std::memory_order_relaxed);
                    if (fi0 >= n_fb) {
                        break;
                    }
                    const int64_t fi1 = std::min<int64_t>(fi0 + 4, n_fb);
                    for (int64_t fi = fi0; fi < fi1; ++fi) {
                        resolve_fb(fi, local_sub);
                    }
                }
            });
        } else {
            std::vector<llama_token> local_sub;
            for (int64_t fi = 0; fi < n_fb; ++fi) {
                resolve_fb(fi, local_sub);
            }
        }

        if (getenv("LLAMA_PLE_PROFILE") && atoi(getenv("LLAMA_PLE_PROFILE")) != 0 && count >= 32) {
            fprintf(stderr, "[ple-align] count=%lld bytes=%zu fallbacks=%lld (%.1f%%)\n",
                    (long long) count, run_bytes.size(), (long long) n_fb, 100.0 * n_fb / (double) count);
        }
    };

    int64_t run_out_start = 0;
    seg = prefix_bytes;
    t_ends.clear();

    for (int64_t i = 0; i < n_toks; ++i) {
        if (is_special_tekken(tekken_vocab, toks[i])) {
            if (!t_ends.empty()) {
                flush_run(run_out_start, (int64_t) t_ends.size(), seg, t_ends);
                t_ends.clear();
            }
            seg.clear();
            out_trigrams[i] = eos_tri;
            run_out_start = i + 1;
        } else {
            if (t_ends.empty()) {
                run_out_start = i;
            }
            seg += tekken_token_bytes(tekken_vocab, toks[i]);
            t_ends.push_back(seg.size());
        }
    }
    if (!t_ends.empty()) {
        flush_run(run_out_start, (int64_t) t_ends.size(), seg, t_ends);
    }
}

bool nemochonk_ple_aligner::align_single_from_window(
        const std::string & window_bytes,
        bool                window_starts_at_boundary,
        std::array<int64_t, 3> & out_tri) const {
    const int64_t eos = cfg.ple_eos_token_id;
    const size_t eff_len = trim_incomplete_utf8(window_bytes.data(), window_bytes.size());
    if (eff_len == 0) {
        out_tri = { eos, eos, eos };
        return true;
    }

    const std::string view = (eff_len == window_bytes.size()) ? window_bytes : window_bytes.substr(0, eff_len);
    std::vector<size_t> chunk_starts;
    try {
        const auto chunks = unicode_regex_split(view, nc_ple_qwen35_regex, /* byte_encode = */ false);
        size_t cb = 0;
        chunk_starts.reserve(chunks.size());
        for (const auto & ch : chunks) {
            chunk_starts.push_back(cb);
            cb += ch.size();
        }
    } catch (const std::exception &) {
        out_tri = { eos, eos, eos };
        return true;
    }

    if (chunk_starts.empty()) {
        out_tri = { eos, eos, eos };
        return true;
    }

    // Need at least 9 chunks when starting mid-document so the first ~2 potentially-split chunks are discarded
    // and we still retain 7 full chunks (6 lookback + current chunk) matching align_document().
    if (!window_starts_at_boundary && chunk_starts.size() < 9) {
        return false;
    }

    const int64_t min_anchor = window_starts_at_boundary ? 0 : 2;
    int64_t anchor = std::max<int64_t>(min_anchor, (int64_t) chunk_starts.size() - 7);
    std::vector<llama_token> sub_ids;
    qwen_tokenize(view.substr(chunk_starts[(size_t) anchor]), sub_ids);
    while (sub_ids.size() < 3 && anchor > min_anchor) {
        anchor = std::max<int64_t>(min_anchor, anchor - 6);
        qwen_tokenize(view.substr(chunk_starts[(size_t) anchor]), sub_ids);
    }
    if (!window_starts_at_boundary && sub_ids.size() < 3) {
        return false;
    }

    const size_t ns = sub_ids.size();
    out_tri[2] = ns >= 1 ? (int64_t) sub_ids[ns - 1] : eos;
    out_tri[1] = ns >= 2 ? (int64_t) sub_ids[ns - 2] : eos;
    out_tri[0] = ns >= 3 ? (int64_t) sub_ids[ns - 3] : eos;
    return true;
}

//
// Per-sequence raw PLE ring cache
//

void nemochonk_ple_seq_cache::ensure(size_t d_mem) {
    if (ring.size() != kMaxEntries) {
        ring.resize(kMaxEntries);
        for (auto & e : ring) {
            e.pos = -1;
            e.tok = LLAMA_TOKEN_NULL;
            e.epoch = 0;
            e.ple_vec.assign(d_mem, 0.0f);
        }
    }
}

const float * nemochonk_ple_seq_cache::lookup(llama_pos pos, llama_token tok, uint64_t epoch) const {
    if (pos < 0 || ring.size() != kMaxEntries) {
        return nullptr;
    }
    const auto & e = ring[(size_t) pos % kMaxEntries];
    if (e.pos == pos && e.tok == tok && e.epoch == epoch) {
        return e.ple_vec.data();
    }
    return nullptr;
}

void nemochonk_ple_seq_cache::store(llama_pos pos, llama_token tok, uint64_t epoch, const float * vec, size_t d_mem) {
    if (pos < 0) {
        return;
    }
    ensure(d_mem);
    auto & e = ring[(size_t) pos % kMaxEntries];
    e.pos = pos;
    e.tok = tok;
    e.epoch = epoch;
    memcpy(e.ple_vec.data(), vec, d_mem * sizeof(float));
}

//
// ple_state loading / scale / TP clone
//

bool nemochonk_ple_load_aligner_only(
        const std::string & adapter_gguf_path,
        nemochonk_ple_aligner & out_aligner,
        std::string & err) {
    ggml_context * meta_ctx = nullptr;
    gguf_init_params params = { /* no_alloc = */ true, /* ctx = */ &meta_ctx };
    gguf_context_ptr gguf_ctx { gguf_init_from_file(adapter_gguf_path.c_str(), params) };
    ggml_context_ptr ctx_guard { meta_ctx };
    if (!gguf_ctx) {
        err = "failed to open adapter GGUF: " + adapter_gguf_path;
        return false;
    }
    if (!nc_ple_parse_config(gguf_ctx.get(), out_aligner.cfg, err)) {
        return false;
    }
    return nc_ple_load_vocab(adapter_gguf_path, out_aligner, err);
}

static bool nc_ple_require_tensor(
        gguf_context * gguf_ctx,
        ggml_context * meta_ctx,
        const std::string & name,
        ggml_type expected_type,
        const std::vector<int64_t> & expected_ne,
        int64_t & out_tid,
        const ggml_tensor * & out_meta,
        std::string & err) {
    out_tid = gguf_find_tensor(gguf_ctx, name.c_str());
    if (out_tid < 0) {
        err = "adapter GGUF missing tensor: " + name;
        return false;
    }
    out_meta = ggml_get_tensor(meta_ctx, name.c_str());
    if (!out_meta || out_meta->type != expected_type) {
        err = "adapter tensor type mismatch for " + name;
        return false;
    }
    for (size_t d = 0; d < expected_ne.size(); ++d) {
        if (out_meta->ne[d] != expected_ne[d]) {
            err = format("adapter tensor %s dim %zu mismatch: got %lld, expected %lld",
                    name.c_str(), d, (long long) out_meta->ne[d], (long long) expected_ne[d]);
            return false;
        }
    }
    return true;
}

static void nc_ple_read_tensor_raw(llama_file & f, size_t data_base, gguf_context * gguf_ctx, int64_t tid, void * dst, size_t nbytes) {
    const size_t offs = data_base + gguf_get_tensor_offset(gguf_ctx, tid);
    f.seek(offs, SEEK_SET);
    f.read_raw(dst, nbytes);
}

static bool nc_ple_load_sites_impl(
        gguf_context * gguf_ctx,
        ggml_context * meta_ctx,
        const std::string & adapter_gguf_path,
        const nemochonk_ple_config & cfg,
        float scale,
        const std::function<ggml_backend_buffer_type_t(int32_t)> & select_buft,
        std::vector<nemochonk_ple_site> & out_sites,
        std::vector<ggml_context_ptr> & out_ctxs,
        std::vector<ggml_backend_buffer_ptr> & out_bufs,
        std::string & err) {
    // Open adapter GGUF file to read raw weight bytes
    std::unique_ptr<llama_file> f;
    try {
        f = std::make_unique<llama_file>(adapter_gguf_path.c_str(), "rb", false);
    } catch (const std::exception & e) {
        err = std::string("failed to open adapter GGUF for reading: ") + e.what();
        return false;
    }
    const size_t data_base = gguf_get_data_offset(gguf_ctx);

    // Group site tensors by target layer buffer type (supports CPU, 1-GPU, layer-split, and TP)
    struct buft_cmp {
        bool operator()(ggml_backend_buffer_type_t a, ggml_backend_buffer_type_t b) const {
            return strcmp(ggml_backend_buft_name(a), ggml_backend_buft_name(b)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context *, buft_cmp> ctx_map;
    std::vector<ggml_context_ptr> new_ctxs;
    std::vector<ggml_backend_buffer_ptr> new_bufs;

    auto get_ctx = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it != ctx_map.end()) {
            return it->second;
        }
        ggml_init_params ip = { /* mem_size = */ 16 * cfg.injection_layers.size() * ggml_tensor_overhead(), nullptr, true };
        ggml_context * c = ggml_init(ip);
        ctx_map[buft] = c;
        new_ctxs.emplace_back(c);
        return c;
    };

    const int64_t D = cfg.d_model;
    const int64_t M = cfg.d_mem;
    const int64_t S = cfg.num_streams;
    const int64_t R = cfg.num_branches;
    const int64_t K = cfg.conv_kernel_size;

    struct pending_site_load {
        size_t s;
        int64_t tid_wvk, tid_conv, tid_cnorm, tid_rlog, tid_nh, tid_nk, tid_gb, tid_ws;
    };
    std::vector<nemochonk_ple_site> new_sites(cfg.injection_layers.size());
    std::vector<pending_site_load> pending(cfg.injection_layers.size());

    for (size_t s = 0; s < cfg.injection_layers.size(); ++s) {
        const std::string p = "ple_reader." + std::to_string(s) + ".";
        const ggml_tensor * tm = nullptr;
        auto & pl = pending[s];
        pl.s = s;
        if (!nc_ple_require_tensor(gguf_ctx, meta_ctx, p + "w_vk", GGML_TYPE_BF16, { M, (1 + R) * D }, pl.tid_wvk, tm, err)) return false;
        if (!nc_ple_require_tensor(gguf_ctx, meta_ctx, p + "ple_conv", GGML_TYPE_F32, { K, M }, pl.tid_conv, tm, err)) return false;
        if (!nc_ple_require_tensor(gguf_ctx, meta_ctx, p + "ple_conv_norm", GGML_TYPE_F32, { M }, pl.tid_cnorm, tm, err)) return false;
        if (!nc_ple_require_tensor(gguf_ctx, meta_ctx, p + "stream_read_logit", GGML_TYPE_F32, { S }, pl.tid_rlog, tm, err)) return false;
        if (!nc_ple_require_tensor(gguf_ctx, meta_ctx, p + "norm_h", GGML_TYPE_F32, { D }, pl.tid_nh, tm, err)) return false;
        if (!nc_ple_require_tensor(gguf_ctx, meta_ctx, p + "norm_k", GGML_TYPE_F32, { D, R }, pl.tid_nk, tm, err)) return false;
        if (!nc_ple_require_tensor(gguf_ctx, meta_ctx, p + "gate_bias", GGML_TYPE_F32, { 1, R }, pl.tid_gb, tm, err)) return false;
        if (!nc_ple_require_tensor(gguf_ctx, meta_ctx, p + "stream_write_scale", GGML_TYPE_F32, { 1, S }, pl.tid_ws, tm, err)) return false;

        ggml_backend_buffer_type_t buft = select_buft(cfg.injection_layers[s]);
        ggml_context * ctx = get_ctx(buft);

        auto & site = new_sites[s];
        site.layer_idx     = cfg.injection_layers[s];
        site.w_vk          = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, M, (1 + R) * D);
        site.ple_conv      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K, M);
        site.ple_conv_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,  M);
        site.read_w        = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,  S);
        site.norm_h        = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,  D);
        site.norm_k        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  D, R);
        site.gate_bias     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  1, R);
        site.write_scale   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  1, S);
        site.mix_eye       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  S, S);

        ggml_format_name(site.w_vk,          "ple_r%zu.w_vk", s);
        ggml_format_name(site.ple_conv,      "ple_r%zu.conv", s);
        ggml_format_name(site.ple_conv_norm, "ple_r%zu.conv_norm", s);
        ggml_format_name(site.read_w,        "ple_r%zu.read_w", s);
        ggml_format_name(site.norm_h,        "ple_r%zu.norm_h", s);
        ggml_format_name(site.norm_k,        "ple_r%zu.norm_k", s);
        ggml_format_name(site.gate_bias,     "ple_r%zu.gate_bias", s);
        ggml_format_name(site.write_scale,   "ple_r%zu.write_scale", s);
        ggml_format_name(site.mix_eye,       "ple_r%zu.mix_eye", s);
    }

    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            err = std::string("failed to allocate PLE reader buffer on ") + ggml_backend_buft_name(buft);
            return false;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        new_bufs.emplace_back(buf);
    }

    std::vector<uint8_t> raw_buf;
    for (const auto & pl : pending) {
        auto & site = new_sites[pl.s];
        auto upload_raw = [&](int64_t tid, ggml_tensor * dst) {
            const size_t nb = ggml_nbytes(dst);
            raw_buf.resize(nb);
            nc_ple_read_tensor_raw(*f, data_base, gguf_ctx, tid, raw_buf.data(), nb);
            ggml_backend_tensor_set(dst, raw_buf.data(), 0, nb);
        };
        upload_raw(pl.tid_wvk,   site.w_vk);
        upload_raw(pl.tid_conv,  site.ple_conv);
        upload_raw(pl.tid_cnorm, site.ple_conv_norm);
        upload_raw(pl.tid_nh,    site.norm_h);
        upload_raw(pl.tid_nk,    site.norm_k);
        upload_raw(pl.tid_gb,    site.gate_bias);

        // Precompute read_w = bf16_round(softmax(float32(stream_read_logit)))
        std::vector<float> logits((size_t) S), read_w((size_t) S);
        nc_ple_read_tensor_raw(*f, data_base, gguf_ctx, pl.tid_rlog, logits.data(), (size_t) S * sizeof(float));
        float max_l = logits[0];
        for (int64_t i = 1; i < S; ++i) max_l = std::max(max_l, logits[(size_t) i]);
        float sum_e = 0.0f;
        for (int64_t i = 0; i < S; ++i) {
            read_w[(size_t) i] = std::exp(logits[(size_t) i] - max_l);
            sum_e += read_w[(size_t) i];
        }
        for (int64_t i = 0; i < S; ++i) {
            read_w[(size_t) i] = nc_ple_bf16_round(read_w[(size_t) i] / sum_e);
        }
        ggml_backend_tensor_set(site.read_w, read_w.data(), 0, (size_t) S * sizeof(float));

        // Base write_scale (scaled by adapter_scale)
        site.base_write_scale.resize((size_t) S);
        nc_ple_read_tensor_raw(*f, data_base, gguf_ctx, pl.tid_ws, site.base_write_scale.data(), (size_t) S * sizeof(float));
        std::vector<float> ws((size_t) S);
        for (int64_t i = 0; i < S; ++i) {
            ws[(size_t) i] = site.base_write_scale[(size_t) i] * scale;
        }
        ggml_backend_tensor_set(site.write_scale, ws.data(), 0, (size_t) S * sizeof(float));

        // Identity matrix [S, S] for wres_write fusion
        std::vector<float> eye((size_t) (S * S), 0.0f);
        for (int64_t i = 0; i < S; ++i) {
            eye[(size_t) (i * S + i)] = 1.0f;
        }
        ggml_backend_tensor_set(site.mix_eye, eye.data(), 0, eye.size() * sizeof(float));
    }

    out_sites = std::move(new_sites);
    out_ctxs  = std::move(new_ctxs);
    out_bufs  = std::move(new_bufs);
    return true;
}

bool nemochonk_ple_load_sites_for_test(
        const std::string & adapter_gguf_path,
        ggml_backend_buffer_type_t buft,
        float scale,
        nemochonk_ple_config & out_cfg,
        std::vector<nemochonk_ple_site> & out_sites,
        std::vector<ggml_context_ptr> & out_ctxs,
        std::vector<ggml_backend_buffer_ptr> & out_bufs,
        std::string & err) {
    ggml_context * meta_ctx = nullptr;
    gguf_init_params params = { /* no_alloc = */ true, /* ctx = */ &meta_ctx };
    gguf_context_ptr gguf_ctx { gguf_init_from_file(adapter_gguf_path.c_str(), params) };
    ggml_context_ptr meta_guard { meta_ctx };
    if (!gguf_ctx || !meta_ctx) {
        err = "failed to open adapter GGUF: " + adapter_gguf_path;
        return false;
    }
    if (!nc_ple_parse_config(gguf_ctx.get(), out_cfg, err)) {
        return false;
    }
    return nc_ple_load_sites_impl(
            gguf_ctx.get(), meta_ctx, adapter_gguf_path, out_cfg, scale,
            [buft](int32_t) { return buft; },
            out_sites, out_ctxs, out_bufs, err);
}

bool llama_model_nemochonk::ple_state::load_from_gguf(
        llama_model_nemochonk & model,
        const std::string & adapter_gguf_path,
        const std::string & ple_table_path,
        float scale,
        float weight_scale_override,
        std::string & err) {
    adapter_path       = adapter_gguf_path;
    adapter_scale      = scale;
    init_adapter_scale = scale;

    ggml_context * meta_ctx = nullptr;
    gguf_init_params params = { /* no_alloc = */ true, /* ctx = */ &meta_ctx };
    gguf_context_ptr gguf_ctx { gguf_init_from_file(adapter_gguf_path.c_str(), params) };
    ggml_context_ptr meta_guard { meta_ctx };
    if (!gguf_ctx || !meta_ctx) {
        err = "failed to open adapter GGUF: " + adapter_gguf_path;
        return false;
    }

    auto new_aligner = std::make_shared<nemochonk_ple_aligner>();
    if (!nc_ple_parse_config(gguf_ctx.get(), new_aligner->cfg, err)) {
        return false;
    }
    const auto & cfg = new_aligner->cfg;

    // Validate injection layers against loaded model
    for (int32_t il : cfg.injection_layers) {
        if (il < 0 || il >= (int32_t) model.hparams.n_layer()) {
            err = format("PLE injection layer %d out of range [0, %u)", il, model.hparams.n_layer());
            return false;
        }
    }
    if ((int32_t) model.hparams.n_embd != cfg.d_model) {
        err = format("PLE d_model mismatch: adapter=%d model=%u", cfg.d_model, model.hparams.n_embd);
        return false;
    }
    if ((int32_t) model.hparams.dsv4_hc_mult != cfg.num_streams) {
        err = format("PLE num_streams mismatch: adapter=%d model=%u", cfg.num_streams, model.hparams.dsv4_hc_mult);
        return false;
    }

    if (!nc_ple_load_vocab(adapter_gguf_path, *new_aligner, err)) {
        return false;
    }

    // Load host PLE table (optional if empty — allowed for standalone reader math unit tests)
    std::shared_ptr<nemochonk_ple_table> new_table;
    if (!ple_table_path.empty()) {
        new_table = std::make_shared<nemochonk_ple_table>();
        if (!new_table->load(ple_table_path, cfg, weight_scale_override, err)) {
            return false;
        }
    }

    std::vector<nemochonk_ple_site> new_sites;
    std::vector<ggml_context_ptr> new_ctxs;
    std::vector<ggml_backend_buffer_ptr> new_bufs;
    if (!nc_ple_load_sites_impl(
            gguf_ctx.get(), meta_ctx, adapter_gguf_path, cfg, scale,
            [&model](int32_t il) { return model.select_buft(il); },
            new_sites, new_ctxs, new_bufs, err)) {
        return false;
    }

    aligner     = std::move(new_aligner);
    table       = std::move(new_table);
    batch_cache = std::make_shared<nemochonk_ple_batch_cache>();
    sites       = std::move(new_sites);
    ctxs        = std::move(new_ctxs);
    bufs        = std::move(new_bufs);

    LLAMA_LOG_INFO("%s: attached %zu PLE reader site(s) (Avalon layers:", __func__, sites.size());
    for (const auto & st : sites) {
        LLAMA_LOG_INFO(" %d", st.layer_idx);
    }
    LLAMA_LOG_INFO(", scale=%.3f, mask_special=%d, table=%s)\n", scale, cfg.mask_special_tokens ? 1 : 0, table ? "ready" : "none");
    return true;
}

bool llama_model_nemochonk::ple_state::set_scale(float scale) {
    return set_site_scales(scale, {});
}

bool llama_model_nemochonk::ple_state::set_site_scales(float global_scale, const std::vector<float> & per_site) {
    adapter_scale = global_scale;
    for (size_t s = 0; s < sites.size(); ++s) {
        auto & site = sites[s];
        if (!site.write_scale || site.base_write_scale.empty()) {
            return false;
        }
        const float site_mult = (s < per_site.size()) ? per_site[s] : 1.0f;
        const float eff_scale = global_scale * site_mult;
        std::vector<float> ws(site.base_write_scale.size());
        for (size_t i = 0; i < ws.size(); ++i) {
            ws[i] = site.base_write_scale[i] * eff_scale;
        }
        ggml_backend_tensor_set(site.write_scale, ws.data(), 0, ws.size() * sizeof(float));
    }
    return true;
}

bool llama_model_nemochonk::ple_state::apply_dev_env_scales() {
    if (!ready()) {
        return false;
    }
    float gscale = init_adapter_scale;
    const char * env_s = std::getenv("LLAMA_NEMOCHONK_PLE_SCALE");
    if (env_s && env_s[0] != '\0') {
        char * endp = nullptr;
        const float parsed = std::strtof(env_s, &endp);
        if (endp != env_s && std::isfinite(parsed)) {
            gscale = parsed;
        }
    }
    std::vector<float> per_site;
    const char * env_sites = std::getenv("LLAMA_NEMOCHONK_PLE_SITE_SCALES");
    if (env_sites && env_sites[0] != '\0') {
        const char * p = env_sites;
        while (*p != '\0') {
            while (*p == ' ' || *p == ',' || *p == ';') {
                ++p;
            }
            if (*p == '\0') {
                break;
            }
            char * endp = nullptr;
            const float v = std::strtof(p, &endp);
            if (endp == p) {
                break;
            }
            if (std::isfinite(v)) {
                per_site.push_back(v);
            }
            p = endp;
        }
    }
    const bool ok = set_site_scales(gscale, per_site);
    LLAMA_LOG_INFO("[ple-dev] applied scales: global=%.4f sites=[", gscale);
    for (size_t s = 0; s < sites.size(); ++s) {
        const float m = (s < per_site.size()) ? per_site[s] : 1.0f;
        LLAMA_LOG_INFO("%sL%d:%.4f", s ? "," : "", sites[s].layer_idx, gscale * m);
    }
    LLAMA_LOG_INFO("] (ok=%d)\n", ok ? 1 : 0);
    return ok;
}

bool llama_model_nemochonk::ple_state::clone_weights_from(
        llama_model_nemochonk & dst_model,
        const ple_state & src,
        std::string & err) {
    if (!src.aligner || src.sites.empty()) {
        err = "source ple_state is not initialized";
        return false;
    }
    adapter_path       = src.adapter_path;
    adapter_scale      = src.adapter_scale;
    init_adapter_scale = src.init_adapter_scale;
    aligner       = src.aligner;     // shared read-only config + Qwen4 vocab
    table         = src.table;       // shared read-only host RAM/mmap table (0 extra host RAM!)
    batch_cache   = src.batch_cache; // shared TP ubatch alignment+gather cache

    const auto & cfg = aligner->cfg;
    const int64_t D = cfg.d_model;
    const int64_t M = cfg.d_mem;
    const int64_t S = cfg.num_streams;
    const int64_t R = cfg.num_branches;
    const int64_t K = cfg.conv_kernel_size;

    struct buft_cmp {
        bool operator()(ggml_backend_buffer_type_t a, ggml_backend_buffer_type_t b) const {
            return strcmp(ggml_backend_buft_name(a), ggml_backend_buft_name(b)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context *, buft_cmp> ctx_map;
    std::vector<ggml_context_ptr> new_ctxs;
    std::vector<ggml_backend_buffer_ptr> new_bufs;

    auto get_ctx = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it != ctx_map.end()) return it->second;
        ggml_init_params ip = { 16 * src.sites.size() * ggml_tensor_overhead(), nullptr, true };
        ggml_context * c = ggml_init(ip);
        ctx_map[buft] = c;
        new_ctxs.emplace_back(c);
        return c;
    };

    std::vector<nemochonk_ple_site> new_sites(src.sites.size());
    for (size_t s = 0; s < src.sites.size(); ++s) {
        const auto & s_src = src.sites[s];
        ggml_backend_buffer_type_t buft = dst_model.select_buft(s_src.layer_idx);
        ggml_context * ctx = get_ctx(buft);

        auto & d = new_sites[s];
        d.layer_idx        = s_src.layer_idx;
        d.base_write_scale = s_src.base_write_scale;
        d.w_vk             = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, M, (1 + R) * D);
        d.ple_conv         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K, M);
        d.ple_conv_norm    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,  M);
        d.read_w           = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,  S);
        d.norm_h           = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,  D);
        d.norm_k           = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  D, R);
        d.gate_bias        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  1, R);
        d.write_scale      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  1, S);
        d.mix_eye          = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  S, S);
    }

    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            err = std::string("failed to allocate TP rank-1 PLE reader buffer on ") + ggml_backend_buft_name(buft);
            return false;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        new_bufs.emplace_back(buf);
    }

    std::vector<uint8_t> tmp;
    auto copy_t = [&](ggml_tensor * dst, const ggml_tensor * st) {
        const size_t nb = ggml_nbytes(st);
        tmp.resize(nb);
        ggml_backend_tensor_get(st, tmp.data(), 0, nb);
        ggml_backend_tensor_set(dst, tmp.data(), 0, nb);
    };

    for (size_t s = 0; s < src.sites.size(); ++s) {
        copy_t(new_sites[s].w_vk,          src.sites[s].w_vk);
        copy_t(new_sites[s].ple_conv,      src.sites[s].ple_conv);
        copy_t(new_sites[s].ple_conv_norm, src.sites[s].ple_conv_norm);
        copy_t(new_sites[s].read_w,        src.sites[s].read_w);
        copy_t(new_sites[s].norm_h,        src.sites[s].norm_h);
        copy_t(new_sites[s].norm_k,        src.sites[s].norm_k);
        copy_t(new_sites[s].gate_bias,     src.sites[s].gate_bias);
        copy_t(new_sites[s].write_scale,   src.sites[s].write_scale);
        copy_t(new_sites[s].mix_eye,       src.sites[s].mix_eye);
    }

    sites = std::move(new_sites);
    ctxs  = std::move(new_ctxs);
    bufs  = std::move(new_bufs);
    return true;
}

//
// Reader GGML forward graph (matches WideResidualEngramReader in engram_reader.py)
//

ggml_tensor * nemochonk_ple_build_reader_graph(
        ggml_context *               ctx0,
        ggml_cgraph *                gf,
        const nemochonk_ple_config & cfg,
        const nemochonk_ple_site &   site,
        ggml_tensor *                streams,
        ggml_tensor *                ple_cur,
        ggml_tensor *                ple_conv_in,
        ggml_tensor *                ple_valid) {
    const int64_t D = cfg.d_model;
    const int64_t M = cfg.d_mem;
    const int64_t S = cfg.num_streams;
    const int64_t R = cfg.num_branches;
    const int64_t n_tokens = ple_cur->ne[1];
    const float eps = cfg.rms_eps;

    // 1. Causal depthwise conv1d(k=4) + RMSNorm + SiLU * 0.25 + residual skip
    ggml_tensor * conv_out  = ggml_reshape_2d(ctx0, ggml_ssm_conv(ctx0, ple_conv_in, site.ple_conv), M, n_tokens);
    ggml_tensor * conv_norm = ggml_mul(ctx0, ggml_rms_norm(ctx0, conv_out, eps), site.ple_conv_norm);
    ggml_tensor * mem       = ggml_add(ctx0, ple_cur, ggml_scale(ctx0, ggml_silu(ctx0, conv_norm), cfg.conv_residual_scale));

    // 2. 3-stream readout + RMSNorm (auto-fuses into wres_read_rms_norm_s3_vec4_f32 on GPU)
    ggml_tensor * h  = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, site.read_w, streams), D, n_tokens);
    ggml_tensor * nh = ggml_mul(ctx0, ggml_rms_norm(ctx0, h, eps), site.norm_h);
    if (gf) {
        ggml_build_forward_expand(gf, nh);
    }

    // 3. Single fused [M, (1+R)*D] BF16 projection + zero-copy strided views for ALL n_tokens.
    //    Avoids the 5-way GEMM split launch penalty while eliminating 120 MiB ggml_cont copies
    //    (rms_norm and binbcast mul both handle arbitrary nb1/nb2 strides on src0).
    ggml_tensor * vk  = ggml_mul_mat(ctx0, site.w_vk, mem);
    ggml_tensor * vk3 = ggml_reshape_3d(ctx0, vk, D, 1 + R, n_tokens);
    ggml_tensor * v   = ggml_view_2d(ctx0, vk3, D, n_tokens, vk3->nb[2], 0);
    ggml_tensor * k   = ggml_view_3d(ctx0, vk3, D, R, n_tokens, vk3->nb[1], vk3->nb[2], vk3->nb[1]);
    ggml_tensor * nk  = ggml_mul(ctx0, ggml_rms_norm(ctx0, k, eps), site.norm_k);

    ggml_tensor * dots     = ggml_sum_rows(ctx0, ggml_mul(ctx0, nk, ggml_reshape_3d(ctx0, nh, D, 1, n_tokens)));
    ggml_tensor * gates    = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_scale(ctx0, dots, 1.0f / sqrtf((float) D)), site.gate_bias));
    ggml_tensor * avg_gate = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_reshape_2d(ctx0, gates, R, n_tokens)), 1.0f / (float) R);
    if (cfg.mask_special_tokens && ple_valid != nullptr) {
        // Zero output delta on special/control tokens (tok < threshold) so streams_out == streams_in bit-for-bit.
        avg_gate = ggml_mul(ctx0, avg_gate, ple_valid);
    }
    ggml_tensor * delta    = ggml_mul(ctx0, v, avg_gate);

    // 4. Per-stream write (matches wres_write fusion pattern: mul_mat(w, u) + mul_mat(mix_eye, streams))
    ggml_tensor * wu  = ggml_mul_mat(ctx0, site.write_scale, ggml_reshape_2d(ctx0, delta, 1, D * n_tokens));
    ggml_tensor * mix = ggml_mul_mat(ctx0, site.mix_eye, streams);
    ggml_tensor * out = ggml_add(ctx0, wu, mix);
    GGML_UNUSED(S);
    if (gf) {
        ggml_build_forward_expand(gf, out);
    }
    return out;
}

//
// Graph input for live NemoChonk trunk inference
//

class llm_graph_input_nemochonk_ple : public llm_graph_input_i {
public:
    llm_graph_input_nemochonk_ple(
            const llama_model_nemochonk & model,
            const llama_kv_cache_context * mctx_attn,
            ggml_tensor * ple_win,
            ggml_tensor * ple_valid) :
        model(model), mctx_attn(mctx_attn), ple_win(ple_win), ple_valid(ple_valid) {}

    ~llm_graph_input_nemochonk_ple() override = default;

    void set_input(const llama_ubatch * ubatch) override {
        const auto & ple = *model.ple;
        const auto & aligner = *ple.aligner;
        const auto & table = *ple.table;
        const auto & cfg = aligner.cfg;
        const auto & tekken = model.vocab;

        const int64_t M = cfg.d_mem;
        const int64_t K = cfg.conv_kernel_size;
        const int64_t hist = K - 1;
        const int64_t n_seq_tokens = ubatch->n_seq_tokens;
        const int64_t n_seqs = ubatch->n_seqs;
        const int64_t win_len = n_seq_tokens + hist;
        const int32_t n_heads = cfg.ple_ngram_heads;

        buf.resize((size_t) (M * win_len * n_seqs));
        std::vector<int64_t> row_ids((size_t) n_heads);
        std::vector<std::array<int64_t, 3>> trigrams;
        std::vector<llama_token> seg_toks;
        std::vector<llama_token> back_toks;

        auto tok_at_ubatch = [&](int64_t idx) -> llama_token {
            if (!ubatch->token || (ubatch->is_mixed() && ubatch->type[idx])) {
                return LLAMA_TOKEN_NULL;
            }
            return ubatch->token[idx];
        };

        auto gather_prefix_bytes = [&](llama_seq_id seq_id, llama_pos pos_end_incl, std::string & out_bytes, bool & hit_boundary) {
            out_bytes.clear();
            hit_boundary = false;
            if (pos_end_incl < 0 || !mctx_attn) {
                hit_boundary = true;
                return;
            }
            // Pull backwards up to a safe lookback window (expand if needed so Qwen chunk count >= 9)
            back_toks.clear();
            int64_t max_back = 64;
            while (true) {
                back_toks.clear();
                bool stopped = false;
                const llama_pos p_min = std::max<llama_pos>(0, pos_end_incl - (llama_pos) max_back + 1);
                for (llama_pos p = pos_end_incl; p >= p_min; --p) {
                    const llama_token t = mctx_attn->get_token_at_pos(seq_id, p);
                    if (t == LLAMA_TOKEN_NULL || aligner.is_special_tekken(tekken, t)) {
                        stopped = true;
                        break;
                    }
                    back_toks.push_back(t);
                    if (p == 0) {
                        stopped = true;
                        break;
                    }
                }
                std::reverse(back_toks.begin(), back_toks.end());
                out_bytes.clear();
                for (llama_token t : back_toks) {
                    out_bytes += aligner.tekken_token_bytes(tekken, t);
                }
                if (!stopped && !out_bytes.empty() && ((uint8_t) out_bytes[0] & 0xC0u) == 0x80u) {
                    // Ensure window starts on a valid UTF-8 codepoint boundary for regex split.
                    size_t skip = 0;
                    while (skip < out_bytes.size() && ((uint8_t) out_bytes[skip] & 0xC0u) == 0x80u) {
                        ++skip;
                    }
                    out_bytes.erase(0, skip);
                }
                if (stopped || max_back >= 4096) {
                    hit_boundary = stopped;
                    return;
                }
                // Check if we already have >= 9 Qwen chunks
                const size_t eff = nemochonk_ple_aligner::trim_incomplete_utf8(out_bytes.data(), out_bytes.size());
                if (eff > 0) {
                    try {
                        const auto chunks = unicode_regex_split(
                                eff == out_bytes.size() ? out_bytes : out_bytes.substr(0, eff),
                                nc_ple_qwen35_regex, false);
                        if (chunks.size() >= 9) {
                            hit_boundary = false;
                            return;
                        }
                    } catch (const std::exception &) {
                        hit_boundary = true;
                        return;
                    }
                }
                max_back *= 2;
            }
        };

        static const bool ple_prof     = getenv("LLAMA_PLE_PROFILE") && atoi(getenv("LLAMA_PLE_PROFILE")) != 0;
        static const bool ple_tp_share = !getenv("LLAMA_PLE_TP_SHARE") || atoi(getenv("LLAMA_PLE_TP_SHARE")) != 0;
        const int64_t t_start_us = (ple_prof && n_seq_tokens >= 32) ? ggml_time_us() : 0;
        int64_t t_tp_wait_us = 0, t_prefix_us = 0, t_align_us = 0, t_gather_us = 0, t_htod_us = 0;
        bool tp_cache_hit = false;

        const uintptr_t kv_tag = (uintptr_t) mctx_attn; // fallback if null
        const void * kv_key_ptr = mctx_attn ? (const void *) mctx_attn->get_kv_ptr() : (const void *) kv_tag;
        const uint64_t kv_epoch = mctx_attn ? mctx_attn->get_ext_epoch() : 0;
        const llama_pos pos0_first = ubatch->pos ? ubatch->pos[0] : 0;

        const bool use_tp_share = ple_tp_share && ple.batch_cache && mctx_attn && !ubatch->is_mixed() && n_seq_tokens >= 2;
        uint64_t batch_key = 0;
        if (use_tp_share) {
            auto fnv_mix = [](uint64_t & h, uint64_t v) {
                h ^= v;
                h *= 1099511628211ULL;
            };
            batch_key = 14695981039346656037ULL;
            fnv_mix(batch_key, kv_epoch);
            fnv_mix(batch_key, (uint64_t) n_seqs);
            fnv_mix(batch_key, (uint64_t) n_seq_tokens);
            fnv_mix(batch_key, (uint64_t) (ubatch->pos ? 1 : 0));
            fnv_mix(batch_key, (uint64_t) (ubatch->token ? 1 : 0));
            const int64_t n_tot = n_seqs * n_seq_tokens;
            for (int64_t i = 0; i < n_tot; ++i) {
                const llama_token tok = tok_at_ubatch(i);
                const llama_pos   pt  = ubatch->pos ? ubatch->pos[i] : (pos0_first + (i % n_seq_tokens));
                const llama_seq_id sid = (ubatch->seq_id && ubatch->seq_id[i]) ? ubatch->seq_id[i][0] : 0;
                fnv_mix(batch_key, (uint64_t) (uint32_t) tok);
                fnv_mix(batch_key, (uint64_t) (uint32_t) pt);
                fnv_mix(batch_key, (uint64_t) (uint32_t) sid);
            }
        }

        const bool use_mask = cfg.mask_special_tokens && ple_valid != nullptr;
        const size_t n_buf_elems = (size_t) (M * win_len * n_seqs);
        const size_t n_valid_elems = (size_t) (n_seq_tokens * n_seqs);
        if (!use_tp_share) {
            buf.resize(n_buf_elems);
            if (use_mask) {
                valid_buf.resize(n_valid_elems);
            }
        }

        auto store_trailing_seq_cache = [&](const float * src_data) {
            std::lock_guard<std::mutex> lock(ple.seq_cache_mu);
            const int64_t t_keep_start = std::max<int64_t>(0, n_seq_tokens - (int64_t) nemochonk_ple_seq_cache::kMaxEntries);
            for (int64_t s = 0; s < n_seqs; ++s) {
                const int64_t base_idx = s * n_seq_tokens;
                const llama_seq_id seq_id = (ubatch->seq_id && ubatch->seq_id[base_idx]) ? ubatch->seq_id[base_idx][0] : 0;
                const llama_pos pos0 = ubatch->pos ? ubatch->pos[base_idx] : 0;
                const uint64_t cache_key = ((uint64_t) (uintptr_t) kv_key_ptr << 8) ^ (uint64_t) (seq_id & 0xFF);
                if (ple.seq_caches.size() > 128) {
                    ple.seq_caches.clear();
                }
                auto & seq_cache = ple.seq_caches[cache_key];
                seq_cache.ensure((size_t) M);
                const float * seq_dst = src_data + (size_t) (s * win_len * M);
                for (int64_t t = t_keep_start; t < n_seq_tokens; ++t) {
                    const llama_pos pt = ubatch->pos ? ubatch->pos[base_idx + t] : (pos0 + t);
                    const llama_token tok = tok_at_ubatch(base_idx + t);
                    seq_cache.store(pt, tok, kv_epoch, seq_dst + (size_t) ((hist + t) * M), (size_t) M);
                }
            }
        };

        bool is_tp_leader = false;
        std::shared_ptr<std::vector<float>> leader_buf;
        std::shared_ptr<const std::vector<float>> follower_buf;
        std::shared_ptr<std::vector<float>> leader_valid;
        std::shared_ptr<const std::vector<float>> follower_valid;
        float * active_buf = buf.data();
        float * active_valid = use_mask ? valid_buf.data() : nullptr;

        nemochonk_ple_batch_cache * bc = use_tp_share ? ple.batch_cache.get() : nullptr;
        if (bc) {
            const int64_t tw0 = t_start_us ? ggml_time_us() : 0;
            std::unique_lock<std::mutex> blk(bc->mu);
            while (bc->in_flight && bc->key == batch_key) {
                bc->cv.wait(blk);
            }
            const bool valid_hit_ok = !use_mask || (bc->shared_valid && bc->shared_valid->size() == n_valid_elems);
            if (bc->valid &&
                bc->key        == batch_key &&
                bc->kv_epoch   == kv_epoch &&
                bc->n_seqs     == n_seqs &&
                bc->n_seq_toks == n_seq_tokens &&
                bc->pos0       == pos0_first &&
                bc->shared_buf &&
                bc->shared_buf->size() == n_buf_elems &&
                valid_hit_ok) {
                follower_buf = bc->shared_buf;
                if (use_mask) {
                    follower_valid = bc->shared_valid;
                }
                tp_cache_hit = true;
            } else if (!bc->in_flight) {
                bc->in_flight = true;
                bc->valid     = false;
                bc->key       = batch_key;
                is_tp_leader  = true;
                if (bc->spare_buf && bc->spare_buf.use_count() == 1) {
                    leader_buf = std::move(bc->spare_buf);
                } else if (bc->shared_buf && bc->shared_buf.use_count() == 1) {
                    leader_buf = std::move(bc->shared_buf);
                } else {
                    leader_buf = std::make_shared<std::vector<float>>();
                }
                if (use_mask) {
                    if (bc->spare_valid && bc->spare_valid.use_count() == 1) {
                        leader_valid = std::move(bc->spare_valid);
                    } else if (bc->shared_valid && bc->shared_valid.use_count() == 1) {
                        leader_valid = std::move(bc->shared_valid);
                    } else {
                        leader_valid = std::make_shared<std::vector<float>>();
                    }
                }
            }
            blk.unlock();
            if (t_start_us) t_tp_wait_us += ggml_time_us() - tw0;
        }

        if (is_tp_leader) {
            leader_buf->resize(n_buf_elems);
            active_buf = leader_buf->data();
            if (use_mask) {
                leader_valid->resize(n_valid_elems);
                active_valid = leader_valid->data();
            }
        } else if (!tp_cache_hit && use_tp_share) {
            buf.resize(n_buf_elems);
            active_buf = buf.data();
            if (use_mask) {
                valid_buf.resize(n_valid_elems);
                active_valid = valid_buf.data();
            }
        }

        struct tp_flight_guard {
            nemochonk_ple_batch_cache * bc = nullptr;
            bool active = false;
            ~tp_flight_guard() {
                if (active && bc) {
                    std::lock_guard<std::mutex> lk(bc->mu);
                    bc->in_flight = false;
                    bc->cv.notify_all();
                }
            }
        } flight_guard { bc, is_tp_leader };

        if (tp_cache_hit) {
            store_trailing_seq_cache(follower_buf->data());
        } else {
            std::vector<int64_t> row_ids_batch;
            std::lock_guard<std::mutex> lock(ple.seq_cache_mu);
            for (int64_t s = 0; s < n_seqs; ++s) {
                const int64_t base_idx = s * n_seq_tokens;
                const llama_seq_id seq_id = (ubatch->seq_id && ubatch->seq_id[base_idx]) ? ubatch->seq_id[base_idx][0] : 0;
                const llama_pos pos0 = ubatch->pos ? ubatch->pos[base_idx] : 0;

                const uint64_t cache_key = ((uint64_t) (uintptr_t) kv_key_ptr << 8) ^ (uint64_t) (seq_id & 0xFF);
                if (ple.seq_caches.size() > 128) {
                    ple.seq_caches.clear();
                }
                auto & seq_cache = ple.seq_caches[cache_key];
                seq_cache.ensure((size_t) M);

                float * seq_dst = active_buf + (size_t) (s * win_len * M);

                // 1. Fill the 3-slot conv1d history [pos0 - 3, pos0 - 2, pos0 - 1]
                const int64_t tp0 = t_start_us ? ggml_time_us() : 0;
                for (int64_t hi = 0; hi < hist; ++hi) {
                    const llama_pos p = pos0 - hist + hi;
                    float * dst_vec = seq_dst + (size_t) (hi * M);
                    if (p < 0 || !mctx_attn) {
                        memset(dst_vec, 0, (size_t) M * sizeof(float));
                        continue;
                    }
                    const llama_token kv_tok = mctx_attn->get_token_at_pos(seq_id, p);
                    if (kv_tok == LLAMA_TOKEN_NULL || (use_mask && aligner.is_special_tekken(tekken, kv_tok))) {
                        memset(dst_vec, 0, (size_t) M * sizeof(float));
                        continue;
                    }
                    if (const float * cached = seq_cache.lookup(p, kv_tok, kv_epoch)) {
                        memcpy(dst_vec, cached, (size_t) M * sizeof(float));
                        continue;
                    }
                    // Cache miss (e.g. after clear / rollback / state_read / seq_cp): recompute exact raw ple_vec from KV history
                    std::array<int64_t, 3> tri = { cfg.ple_eos_token_id, cfg.ple_eos_token_id, cfg.ple_eos_token_id };
                    if (!aligner.is_special_tekken(tekken, kv_tok)) {
                        std::string win_bytes;
                        bool hit_b = false;
                        gather_prefix_bytes(seq_id, p, win_bytes, hit_b);
                        aligner.align_single_from_window(win_bytes, hit_b, tri);
                    }
                    aligner.hash_trigram(tri, row_ids.data());
                    table.gather_token(row_ids.data(), n_heads, dst_vec);
                    seq_cache.store(p, kv_tok, kv_epoch, dst_vec, (size_t) M);
                }
                if (t_start_us) t_prefix_us += ggml_time_us() - tp0;

                // 2. Fill current n_seq_tokens vectors
                if (n_seq_tokens >= 2) {
                    const int64_t tp1 = t_start_us ? ggml_time_us() : 0;
                    seg_toks.resize((size_t) n_seq_tokens);
                    for (int64_t t = 0; t < n_seq_tokens; ++t) {
                        seg_toks[(size_t) t] = tok_at_ubatch(base_idx + t);
                        if (use_mask) {
                            active_valid[base_idx + t] = aligner.is_special_tekken(tekken, seg_toks[(size_t) t]) ? 0.0f : 1.0f;
                        }
                    }
                    std::string prefix_bytes;
                    if (pos0 > 0 && !aligner.is_special_tekken(tekken, seg_toks[0])) {
                        bool hit_b = false;
                        gather_prefix_bytes(seq_id, pos0 - 1, prefix_bytes, hit_b);
                    }
                    if (t_start_us) t_prefix_us += ggml_time_us() - tp1;
                    const int64_t ta0 = t_start_us ? ggml_time_us() : 0;
                    trigrams.resize((size_t) n_seq_tokens);
                    aligner.align_segment_prefill(tekken, seg_toks.data(), n_seq_tokens, prefix_bytes, trigrams.data());
                    if (t_start_us) t_align_us += ggml_time_us() - ta0;
                    const int64_t tg0 = t_start_us ? ggml_time_us() : 0;
                    row_ids_batch.resize((size_t) (n_seq_tokens * n_heads));
                    auto fill_hash_row = [&](int64_t t) {
                        int64_t * dst_r = row_ids_batch.data() + (size_t) (t * n_heads);
                        if (use_mask && active_valid[base_idx + t] == 0.0f) {
                            for (int32_t h = 0; h < n_heads; ++h) {
                                dst_r[h] = -1;
                            }
                            return;
                        }
                        aligner.hash_trigram(trigrams[(size_t) t], dst_r);
                    };
                    if (n_seq_tokens >= 64 && nc_ple_default_threads() > 1) {
                        nc_ple_pool().run((int) std::min<int64_t>(n_seq_tokens / 32, nc_ple_default_threads()), [&](int tid, int nth) {
                            const int64_t t0 = (n_seq_tokens * tid) / nth;
                            const int64_t t1 = (n_seq_tokens * (tid + 1)) / nth;
                            for (int64_t t = t0; t < t1; ++t) {
                                fill_hash_row(t);
                            }
                        });
                    } else {
                        for (int64_t t = 0; t < n_seq_tokens; ++t) {
                            fill_hash_row(t);
                        }
                    }
                    table.gather_batch(row_ids_batch.data(), n_seq_tokens, n_heads, seq_dst + (size_t) (hist * M));
                    const int64_t t_keep_start = std::max<int64_t>(0, n_seq_tokens - (int64_t) nemochonk_ple_seq_cache::kMaxEntries);
                    for (int64_t t = t_keep_start; t < n_seq_tokens; ++t) {
                        const llama_pos pt = ubatch->pos ? ubatch->pos[base_idx + t] : (pos0 + t);
                        seq_cache.store(pt, seg_toks[(size_t) t], kv_epoch, seq_dst + (size_t) ((hist + t) * M), (size_t) M);
                    }
                    if (t_start_us) t_gather_us += ggml_time_us() - tg0;
                } else {
                    for (int64_t t = 0; t < n_seq_tokens; ++t) {
                        const llama_token cur_tok = tok_at_ubatch(base_idx + t);
                        const llama_pos pt = ubatch->pos ? ubatch->pos[base_idx + t] : (pos0 + t);
                        float * dst_vec = seq_dst + (size_t) ((hist + t) * M);
                        const bool is_spec = aligner.is_special_tekken(tekken, cur_tok);
                        if (use_mask) {
                            active_valid[base_idx + t] = is_spec ? 0.0f : 1.0f;
                            if (is_spec) {
                                memset(dst_vec, 0, (size_t) M * sizeof(float));
                                seq_cache.store(pt, cur_tok, kv_epoch, dst_vec, (size_t) M);
                                continue;
                            }
                        }
                        std::array<int64_t, 3> tri = { cfg.ple_eos_token_id, cfg.ple_eos_token_id, cfg.ple_eos_token_id };
                        if (!is_spec) {
                            std::string win_bytes;
                            bool hit_b = false;
                            if (pt > 0) {
                                gather_prefix_bytes(seq_id, pt - 1, win_bytes, hit_b);
                            } else {
                                hit_b = true;
                            }
                            win_bytes += aligner.tekken_token_bytes(tekken, cur_tok);
                            aligner.align_single_from_window(win_bytes, hit_b, tri);
                        }
                        aligner.hash_trigram(tri, row_ids.data());
                        table.gather_token(row_ids.data(), n_heads, dst_vec);
                        seq_cache.store(pt, cur_tok, kv_epoch, dst_vec, (size_t) M);
                    }
                }
            }

            if (is_tp_leader && bc) {
                std::lock_guard<std::mutex> blk(bc->mu);
                if (bc->shared_buf && bc->shared_buf.use_count() == 1 && !bc->spare_buf) {
                    bc->spare_buf = std::move(bc->shared_buf);
                }
                bc->shared_buf = leader_buf;
                if (use_mask) {
                    if (bc->shared_valid && bc->shared_valid.use_count() == 1 && !bc->spare_valid) {
                        bc->spare_valid = std::move(bc->shared_valid);
                    }
                    bc->shared_valid = leader_valid;
                }
                bc->kv_epoch   = kv_epoch;
                bc->n_seqs     = n_seqs;
                bc->n_seq_toks = n_seq_tokens;
                bc->pos0       = pos0_first;
                bc->valid      = true;
                bc->in_flight  = false;
                flight_guard.active = false;
                bc->cv.notify_all();
            }
        }

        const float * upload_ptr = tp_cache_hit ? follower_buf->data() : active_buf;
        const int64_t th0 = t_start_us ? ggml_time_us() : 0;
        ggml_backend_tensor_set(ple_win, upload_ptr, 0, n_buf_elems * sizeof(float));
        if (use_mask) {
            const float * upload_valid_ptr = tp_cache_hit ? follower_valid->data() : active_valid;
            ggml_backend_tensor_set(ple_valid, upload_valid_ptr, 0, n_valid_elems * sizeof(float));
        }
        if (t_start_us) {
            t_htod_us = ggml_time_us() - th0;
            const int64_t tot_us = ggml_time_us() - t_start_us;
            fprintf(stderr, "[ple-prof] rank=%d hit=%d n_toks=%lld n_seqs=%lld total=%.2f ms (tp_wait=%.2f prefix=%.2f align=%.2f gather=%.2f htod=%.2f)\n",
                    llama_tp_get_rank(), tp_cache_hit ? 1 : 0, (long long) (n_seq_tokens * n_seqs), (long long) n_seqs,
                    tot_us / 1000.0, t_tp_wait_us / 1000.0, t_prefix_us / 1000.0, t_align_us / 1000.0, t_gather_us / 1000.0, t_htod_us / 1000.0);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        const auto * hyb = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        mctx_attn = hyb ? hyb->get_attn() : nullptr;
        const auto & cfg = model.ple->aligner->cfg;
        return ple_win != nullptr &&
               ple_win->ne[0] == cfg.d_mem &&
               ple_win->ne[1] == (int64_t) params.ubatch.n_seq_tokens + (cfg.conv_kernel_size - 1) &&
               ple_win->ne[2] == (int64_t) params.ubatch.n_seqs &&
               (!cfg.mask_special_tokens || (ple_valid != nullptr && ple_valid->ne[1] == (int64_t) params.ubatch.n_tokens));
    }

private:
    const llama_model_nemochonk & model;
    const llama_kv_cache_context * mctx_attn;
    ggml_tensor * ple_win;
    ggml_tensor * ple_valid;
    std::vector<float> buf;
    std::vector<float> valid_buf;
};

std::unique_ptr<llm_graph_input_i> nemochonk_ple_make_graph_input(
        const llama_model_nemochonk &  model,
        const llama_kv_cache_context * mctx_attn,
        ggml_tensor *                  ple_win,
        ggml_tensor *                  ple_valid) {
    return std::make_unique<llm_graph_input_nemochonk_ple>(model, mctx_attn, ple_win, ple_valid);
}
