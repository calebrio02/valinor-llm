#pragma once

#include "ggml-cpp.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

class llama_kv_cache;
class llama_kv_cache_context;
struct llama_ubatch;
class llm_graph_input_i;

// Portable NemoChonk Qwen4 PLE adapter runtime (`nemochonk_qwen_ple_v1`).
// Isolated from all other architectures; only active on LLM_ARCH_NEMOCHONK when explicitly loaded.

struct nemochonk_ple_config {
    std::vector<int32_t> injection_layers;      // Avalon 40-block indices (e.g. [1, 14])
    std::vector<int32_t> nemo_injection_layers; // Provenance NeMo 44-block indices (e.g. [3, 16])

    int32_t  d_model             = 3072;
    int32_t  d_mem               = 2048;
    int32_t  num_streams         = 3;
    int32_t  num_branches        = 4;
    int32_t  conv_kernel_size    = 4;
    float    rms_eps             = 1e-6f;
    float    conv_residual_scale = 0.25f;
    uint32_t tekken_special_off  = 1000;
    bool     mask_special_tokens = false;

    uint64_t ple_num_rows        = 160003584;
    int32_t  ple_head_dim        = 128;
    int32_t  ple_ngram_heads     = 16;
    int64_t  ple_eos_token_id    = 248044;
    float    ple_weight_scale    = 1.0f;
    bool     has_weight_scale    = false;

    std::array<int64_t, 3>  layer_multipliers = {};
    std::vector<int64_t>    head_vocab_sizes;
    std::vector<int64_t>    head_offsets;
};

// Frozen host-RAM / mmap Qwen4 PLE table. Supports both:
//   1. Flat FP8 E4M3FN binary (`ple_table.bin`) with exact BF16-rounded scalar dequantization
//   2. GGUF carrying `per_layer_token_embd.weight` (e.g. Qwen4 shard 3, Q5_1 / F32 / etc.)
struct nemochonk_ple_table {
    std::string path;
    bool        is_gguf          = false;
    uint64_t    num_rows         = 0;
    int32_t     d_head           = 0;
    int32_t     ngram_heads      = 0;
    int32_t     d_mem            = 0;
    size_t      data_offs        = 0;
    size_t      row_bytes        = 0;
    ggml_type   table_type       = GGML_TYPE_COUNT;
    float       weight_scale     = 1.0f;
    bool        has_weight_scale = false;

    std::unique_ptr<struct llama_file> file;
    std::unique_ptr<struct llama_mmap> mapping;
    ggml_to_float_t to_float = nullptr;
    std::array<float, 256> fp8_lut = {};

    bool load(const std::string & table_path, const nemochonk_ple_config & cfg, float weight_scale_override, std::string & err);
    void gather_row(int64_t row_id, float * dst) const;
    void gather_token(const int64_t * row_ids, int32_t n_heads, float * dst_d_mem) const;
    void gather_batch(const int64_t * row_ids_flat, int64_t n_toks, int32_t n_heads, float * dst_flat) const;
};

// Online causal dual-tokenizer (Tekken v15 bytes -> Qwen4 BPE) & bit-exact signed-modulo 16-head hasher.
struct nemochonk_ple_aligner {
    nemochonk_ple_config           cfg;
    std::shared_ptr<llama_vocab>   qwen_vocab;
    std::vector<uint32_t>          qwen_id_byte_len;
    int32_t                        heads_per_ngram = 8;

    static inline int64_t py_remainder(int64_t a, int64_t b) {
        const int64_t r = a % b;
        return (r < 0) ? (r + b) : r;
    }

    static size_t trim_incomplete_utf8(const char * data, size_t len);

    bool is_special_tekken(const llama_vocab & tekken_vocab, llama_token tok) const;
    std::string tekken_token_bytes(const llama_vocab & tekken_vocab, llama_token tok) const;

    // Bit-exact match to PyTorch `CausalDualTokenizer.hash_trigrams_to_rows`
    void hash_trigram(const std::array<int64_t, 3> & tri, int64_t * out_rows) const;

    // Batch prefill alignment matching `CausalDualTokenizer.align_document` (fast path + 6-chunk rolling fallback).
    // `prefix_bytes` contains preceding regular-token bytes before `toks[0]` (empty at sequence start or after a special token).
    // `toks` may contain special tokens (which emit EOS trigram and reset the rolling byte buffer).
    void align_segment_prefill(
            const llama_vocab & tekken_vocab,
            const llama_token * toks,
            int64_t             n_toks,
            const std::string & prefix_bytes,
            std::array<int64_t, 3> * out_trigrams) const;

    // Single-token online causal alignment from a rolling tail of UTF-8 bytes.
    // Returns false if `!window_starts_at_boundary` and fewer than 9 Qwen chunks were found (caller should widen lookback).
    bool align_single_from_window(
            const std::string & window_bytes,
            bool                window_starts_at_boundary,
            std::array<int64_t, 3> & out_tri) const;

    // Public convenience helper used by unit tests to tokenize UTF-8 bytes with the embedded Qwen4 vocab.
    void qwen_tokenize(const std::string & text, std::vector<llama_token> & out) const;
};

struct nemochonk_ple_site {
    int32_t layer_idx = -1; // Avalon block index (e.g. 1 or 14)

    ggml_tensor * w_vk          = nullptr; // BF16 [d_mem, (1 + R) * d_model]
    ggml_tensor * ple_conv      = nullptr; // F32  [conv_k, d_mem]
    ggml_tensor * ple_conv_norm = nullptr; // F32  [d_mem]
    ggml_tensor * read_w        = nullptr; // F32  [num_streams]  (softmax of stream_read_logit)
    ggml_tensor * norm_h        = nullptr; // F32  [d_model]
    ggml_tensor * norm_k        = nullptr; // F32  [d_model, R]
    ggml_tensor * gate_bias     = nullptr; // F32  [1, R]
    ggml_tensor * write_scale   = nullptr; // F32  [1, num_streams] (scaled by adapter_scale)
    ggml_tensor * mix_eye       = nullptr; // F32  [num_streams, num_streams] (identity for wres_write fusion)

    std::vector<float> base_write_scale; // unscaled stream_write_scale[num_streams]
};

struct nemochonk_ple_seq_entry {
    llama_pos          pos   = -1;
    llama_token        tok   = LLAMA_TOKEN_NULL;
    uint64_t           epoch = 0;
    std::vector<float> ple_vec; // [d_mem]
};

struct nemochonk_ple_seq_cache {
    static constexpr size_t kMaxEntries = 64;
    std::vector<nemochonk_ple_seq_entry> ring; // indexed by (pos >= 0 ? pos % kMaxEntries : 0)

    void ensure(size_t d_mem);
    const float * lookup(llama_pos pos, llama_token tok, uint64_t epoch) const;
    void store(llama_pos pos, llama_token tok, uint64_t epoch, const float * vec, size_t d_mem);
};

struct nemochonk_ple_batch_cache {
    std::mutex              mu;
    std::condition_variable cv;
    bool                    in_flight  = false;
    bool                    valid      = false;
    uint64_t                key        = 0;
    uint64_t                kv_epoch   = 0;
    int64_t                 n_seqs     = 0;
    int64_t                 n_seq_toks = 0;
    llama_pos               pos0       = 0;
    std::shared_ptr<std::vector<float>> shared_buf;
    std::shared_ptr<std::vector<float>> spare_buf;
    std::shared_ptr<std::vector<float>> shared_valid;
    std::shared_ptr<std::vector<float>> spare_valid;
};

struct llama_model_nemochonk::ple_state {
    std::string adapter_path;
    float       adapter_scale      = 1.0f;
    float       init_adapter_scale = 1.0f;

    std::shared_ptr<nemochonk_ple_aligner>     aligner;
    std::shared_ptr<nemochonk_ple_table>       table;
    std::shared_ptr<nemochonk_ple_batch_cache> batch_cache;

    std::vector<nemochonk_ple_site>       sites;
    std::vector<ggml_context_ptr>         ctxs;
    std::vector<ggml_backend_buffer_ptr>  bufs;

    // CPU-side per-(kv_cache, seq_id) ring cache of recent raw ple_vec vectors (keyed by pointer + seq_id)
    // Validated against kv_cache ext.tok on every lookup so clear/seq_rm/seq_cp/rollback are always exact.
    mutable std::mutex seq_cache_mu;
    mutable std::unordered_map<uint64_t, nemochonk_ple_seq_cache> seq_caches;

    bool ready() const {
        return aligner && table && !sites.empty();
    }

    int site_for_layer(int il) const {
        for (size_t i = 0; i < sites.size(); ++i) {
            if (sites[i].layer_idx == il) {
                return (int) i;
            }
        }
        return -1;
    }

    bool load_from_gguf(
            llama_model_nemochonk & model,
            const std::string & adapter_gguf_path,
            const std::string & ple_table_path,
            float scale,
            float weight_scale_override,
            std::string & err);

    bool set_scale(float scale);
    bool set_site_scales(float global_scale, const std::vector<float> & per_site);
    bool apply_dev_env_scales();

    bool clone_weights_from(
            llama_model_nemochonk & dst_model,
            const ple_state & src,
            std::string & err);
};

// Graph builder helper: builds the standalone WideResidualEngramReader subgraph for unit tests or trunk injection.
ggml_tensor * nemochonk_ple_build_reader_graph(
        ggml_context *               ctx0,
        ggml_cgraph *                gf,
        const nemochonk_ple_config & cfg,
        const nemochonk_ple_site &   site,
        ggml_tensor *                streams,      // F32 [num_streams, d_model * n_tokens]
        ggml_tensor *                ple_cur,      // F32 [d_mem, n_tokens]
        ggml_tensor *                ple_conv_in,  // F32 [n_seq_tokens + conv_k - 1, d_mem, n_seqs]
        ggml_tensor *                ple_valid = nullptr); // Optional F32 [1, n_tokens] (1=regular, 0=special)

// Helper to create the graph input for a NemoChonk trunk forward pass.
std::unique_ptr<llm_graph_input_i> nemochonk_ple_make_graph_input(
        const llama_model_nemochonk &  model,
        const llama_kv_cache_context * mctx_attn,
        ggml_tensor *                  ple_win,
        ggml_tensor *                  ple_valid = nullptr);

// Internal helper: load adapter metadata & Qwen4 vocab without allocating device tensors (for unit tests).
bool nemochonk_ple_load_aligner_only(
        const std::string & adapter_gguf_path,
        nemochonk_ple_aligner & out_aligner,
        std::string & err);

// Internal helper: load reader site tensors onto `buft` using the exact production loader path (for unit tests).
bool nemochonk_ple_load_sites_for_test(
        const std::string & adapter_gguf_path,
        ggml_backend_buffer_type_t buft,
        float scale,
        nemochonk_ple_config & out_cfg,
        std::vector<nemochonk_ple_site> & out_sites,
        std::vector<ggml_context_ptr> & out_ctxs,
        std::vector<ggml_backend_buffer_ptr> & out_bufs,
        std::string & err);

// Internal helper: convert float8_e4m3fn byte to exact FP32 (bit-exact with PyTorch float8_e4m3fn).
float nemochonk_ple_fp8_e4m3fn_to_f32(uint8_t b);
