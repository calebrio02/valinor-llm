#include "llama.h"
#include "llama-ext.h"
#include "llama-mmap.h"
#include "llama-vocab.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "models/models.h"
#include "models/nemochonk-ple.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

// Binary reader helpers (little-endian host)
struct bin_reader {
    std::ifstream ifs;
    explicit bin_reader(const std::string & path) : ifs(path, std::ios::binary) {}
    bool ok() const { return ifs.good(); }

    template <typename T>
    bool read_val(T & v) {
        return (bool) ifs.read(reinterpret_cast<char *>(&v), sizeof(T));
    }

    template <typename T>
    bool read_vec(std::vector<T> & v, size_t n) {
        v.resize(n);
        if (n == 0) return true;
        return (bool) ifs.read(reinterpret_cast<char *>(v.data()), n * sizeof(T));
    }

    bool read_str(std::string & s, size_t n) {
        s.resize(n);
        if (n == 0) return true;
        return (bool) ifs.read(&s[0], n);
    }
};

static std::string get_arg(int argc, char ** argv, const char * flag, const char * def = "") {
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], flag) == 0) {
            return argv[i + 1];
        }
    }
    return def;
}

static bool has_flag(int argc, char ** argv, const char * flag) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], flag) == 0) {
            return true;
        }
    }
    return false;
}

static float max_abs_diff(const float * a, const float * b, size_t n, size_t * out_idx = nullptr) {
    float mx = 0.0f;
    size_t idx = 0;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (std::isnan(d) || d > mx) {
            mx = d;
            idx = i;
        }
    }
    if (out_idx) *out_idx = idx;
    return mx;
}

// ============================================================================
// Mode 1: hash-parity
// ============================================================================
// Fixture format (little-endian):
//   uint32 magic = 0x4E504C48 ("NPLH")
//   uint32 n_direct
//   For each direct case:
//     int64 tri[3]
//     int64 expected_rows[16]
//   uint32 n_docs
//   For each doc:
//     uint32 name_len; char name[name_len]
//     uint32 n_toks
//     int32  toks[n_toks]
//     int64  expected_trigrams[n_toks * 3]
//     int64  expected_rows[n_toks * 16]
static int run_hash_parity(const std::string & adapter_path, const std::string & tekken_gguf, const std::string & fixture_path) {
    if (adapter_path.empty() || tekken_gguf.empty() || fixture_path.empty()) {
        fprintf(stderr, "hash-parity requires --adapter, --tekken-vocab, and --fixture\n");
        return 2;
    }

    nemochonk_ple_aligner aligner;
    std::string err;
    if (!nemochonk_ple_load_aligner_only(adapter_path, aligner, err)) {
        fprintf(stderr, "FAIL: load aligner: %s\n", err.c_str());
        return 1;
    }

    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * tmodel = llama_model_load_from_file(tekken_gguf.c_str(), mp);
    if (!tmodel) {
        fprintf(stderr, "FAIL: load tekken vocab GGUF: %s\n", tekken_gguf.c_str());
        return 1;
    }
    const llama_vocab * tekken = llama_model_get_vocab(tmodel);

    bin_reader br(fixture_path);
    if (!br.ok()) {
        fprintf(stderr, "FAIL: cannot open fixture: %s\n", fixture_path.c_str());
        llama_model_free(tmodel);
        return 1;
    }

    uint32_t magic = 0, n_direct = 0;
    if (!br.read_val(magic) || magic != 0x4E504C48u || !br.read_val(n_direct)) {
        fprintf(stderr, "FAIL: bad hash-parity fixture header\n");
        llama_model_free(tmodel);
        return 1;
    }

    int64_t direct_mismatches = 0;
    std::array<int64_t, 16> rows_got = {};
    for (uint32_t i = 0; i < n_direct; ++i) {
        std::vector<int64_t> tri_v, exp_v;
        if (!br.read_vec(tri_v, 3) || !br.read_vec(exp_v, 16)) {
            fprintf(stderr, "FAIL: truncated direct case %u\n", i);
            llama_model_free(tmodel);
            return 1;
        }
        const std::array<int64_t, 3> tri = { tri_v[0], tri_v[1], tri_v[2] };
        aligner.hash_trigram(tri, rows_got.data());
        for (int h = 0; h < 16; ++h) {
            if (rows_got[h] != exp_v[h]) {
                if (direct_mismatches < 10) {
                    fprintf(stderr, "  DIRECT MISMATCH case=%u tri=[%lld,%lld,%lld] head=%d got=%lld exp=%lld\n",
                            i, (long long) tri[0], (long long) tri[1], (long long) tri[2],
                            h, (long long) rows_got[h], (long long) exp_v[h]);
                }
                ++direct_mismatches;
            }
        }
    }

    uint32_t n_docs = 0;
    if (!br.read_val(n_docs)) {
        fprintf(stderr, "FAIL: truncated n_docs\n");
        llama_model_free(tmodel);
        return 1;
    }

    int64_t total_toks = 0;
    int64_t prefill_tri_miss = 0, prefill_row_miss = 0;
    int64_t stream_tri_miss = 0, stream_row_miss = 0;

    for (uint32_t d = 0; d < n_docs; ++d) {
        uint32_t name_len = 0, n_toks = 0;
        std::string name;
        std::vector<int32_t> toks_i32;
        std::vector<int64_t> exp_tris, exp_rows;
        if (!br.read_val(name_len) || !br.read_str(name, name_len) ||
            !br.read_val(n_toks) || !br.read_vec(toks_i32, n_toks) ||
            !br.read_vec(exp_tris, (size_t) n_toks * 3) ||
            !br.read_vec(exp_rows, (size_t) n_toks * 16)) {
            fprintf(stderr, "FAIL: truncated doc %u\n", d);
            llama_model_free(tmodel);
            return 1;
        }
        std::vector<llama_token> toks(n_toks);
        for (uint32_t t = 0; t < n_toks; ++t) toks[t] = toks_i32[t];

        // A. Prefill path
        std::vector<std::array<int64_t, 3>> got_tris(n_toks);
        aligner.align_segment_prefill(*tekken, toks.data(), (int64_t) n_toks, "", got_tris.data());
        int64_t doc_pm = 0;
        for (uint32_t t = 0; t < n_toks; ++t) {
            for (int j = 0; j < 3; ++j) {
                if (got_tris[t][j] != exp_tris[(size_t) t * 3 + j]) {
                    if (prefill_tri_miss < 10) {
                        fprintf(stderr, "  PREFILL TRI MISMATCH doc='%s' t=%u tok=%d got=[%lld,%lld,%lld] exp=[%lld,%lld,%lld]\n",
                                name.c_str(), t, toks[t],
                                (long long) got_tris[t][0], (long long) got_tris[t][1], (long long) got_tris[t][2],
                                (long long) exp_tris[(size_t) t * 3 + 0], (long long) exp_tris[(size_t) t * 3 + 1], (long long) exp_tris[(size_t) t * 3 + 2]);
                    }
                    ++prefill_tri_miss;
                    ++doc_pm;
                    break;
                }
            }
            aligner.hash_trigram(got_tris[t], rows_got.data());
            for (int h = 0; h < 16; ++h) {
                if (rows_got[h] != exp_rows[(size_t) t * 16 + h]) {
                    if (prefill_row_miss < 10) {
                        fprintf(stderr, "  PREFILL ROW MISMATCH doc='%s' t=%u head=%d got=%lld exp=%lld\n",
                                name.c_str(), t, h, (long long) rows_got[h], (long long) exp_rows[(size_t) t * 16 + h]);
                    }
                    ++prefill_row_miss;
                }
            }
        }

        // B. Streaming 1-token-at-a-time path (with lookback widening on false)
        const int64_t eos = aligner.cfg.ple_eos_token_id;
        int64_t doc_sm = 0;
        std::vector<std::string> tok_bytes;
        tok_bytes.reserve(n_toks);
        size_t seg_start = 0;
        for (uint32_t t = 0; t < n_toks; ++t) {
            std::array<int64_t, 3> tri = { eos, eos, eos };
            if (aligner.is_special_tekken(*tekken, toks[t])) {
                tok_bytes.emplace_back();
                seg_start = t + 1;
            } else {
                tok_bytes.push_back(aligner.tekken_token_bytes(*tekken, toks[t]));
                size_t back = 8;
                while (true) {
                    const size_t start = (t + 1 - seg_start <= back) ? seg_start : (t + 1 - back);
                    const bool hit_b = (start == seg_start);
                    std::string win;
                    for (size_t k = start; k <= t; ++k) win += tok_bytes[k];
                    if (!hit_b && !win.empty() && ((uint8_t) win[0] & 0xC0u) == 0x80u) {
                        size_t skip = 0;
                        while (skip < win.size() && ((uint8_t) win[skip] & 0xC0u) == 0x80u) ++skip;
                        win.erase(0, skip);
                    }
                    if (aligner.align_single_from_window(win, hit_b, tri) || hit_b || back >= 4096) {
                        break;
                    }
                    back *= 2;
                }
            }
            for (int j = 0; j < 3; ++j) {
                if (tri[j] != exp_tris[(size_t) t * 3 + j]) {
                    if (stream_tri_miss < 10) {
                        fprintf(stderr, "  STREAM TRI MISMATCH doc='%s' t=%u tok=%d got=[%lld,%lld,%lld] exp=[%lld,%lld,%lld]\n",
                                name.c_str(), t, toks[t],
                                (long long) tri[0], (long long) tri[1], (long long) tri[2],
                                (long long) exp_tris[(size_t) t * 3 + 0], (long long) exp_tris[(size_t) t * 3 + 1], (long long) exp_tris[(size_t) t * 3 + 2]);
                    }
                    ++stream_tri_miss;
                    ++doc_sm;
                    break;
                }
            }
            aligner.hash_trigram(tri, rows_got.data());
            for (int h = 0; h < 16; ++h) {
                if (rows_got[h] != exp_rows[(size_t) t * 16 + h]) {
                    ++stream_row_miss;
                }
            }
        }

        printf("  doc[%u] %-24s toks=%3u  prefill_miss=%lld  stream_miss=%lld\n",
                d, name.c_str(), n_toks, (long long) doc_pm, (long long) doc_sm);
        total_toks += n_toks;
    }

    llama_model_free(tmodel);

    printf("hash-parity summary: direct_cases=%u direct_miss=%lld  docs=%u total_toks=%lld  prefill_tri_miss=%lld prefill_row_miss=%lld  stream_tri_miss=%lld stream_row_miss=%lld\n",
            n_direct, (long long) direct_mismatches, n_docs, (long long) total_toks,
            (long long) prefill_tri_miss, (long long) prefill_row_miss,
            (long long) stream_tri_miss, (long long) stream_row_miss);

    const bool pass = (direct_mismatches == 0 && prefill_tri_miss == 0 && prefill_row_miss == 0 &&
                       stream_tri_miss == 0 && stream_row_miss == 0);
    printf("hash-parity: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// ============================================================================
// Mode 2: gather-parity
// ============================================================================
// Fixture format (little-endian):
//   uint32 magic = 0x4E504C47 ("NPLG")
//   uint64 num_rows
//   uint32 d_head
//   uint32 n_heads
//   float  weight_scale
//   uint32 n_tokens
//   int64  row_ids[n_tokens * n_heads]
//   float  exp_fp8[n_tokens * n_heads * d_head]
//   float  exp_gguf_f32[n_tokens * n_heads * d_head]
//   float  exp_gguf_q51[n_tokens * n_heads * d_head]
static int run_gather_parity(
        const std::string & adapter_path,
        const std::string & fp8_table_path,
        const std::string & gguf_f32_path,
        const std::string & gguf_q51_path,
        const std::string & fixture_path) {
    if (adapter_path.empty() || fp8_table_path.empty() || fixture_path.empty()) {
        fprintf(stderr, "gather-parity requires --adapter, --fp8-table, and --fixture\n");
        return 2;
    }

    nemochonk_ple_aligner aligner;
    std::string err;
    if (!nemochonk_ple_load_aligner_only(adapter_path, aligner, err)) {
        fprintf(stderr, "FAIL: load aligner: %s\n", err.c_str());
        return 1;
    }

    bin_reader br(fixture_path);
    uint32_t magic = 0, d_head = 0, n_heads = 0, n_tokens = 0;
    uint64_t num_rows = 0;
    float wscale = 1.0f;
    if (!br.ok() || !br.read_val(magic) || magic != 0x4E504C47u ||
        !br.read_val(num_rows) || !br.read_val(d_head) || !br.read_val(n_heads) ||
        !br.read_val(wscale) || !br.read_val(n_tokens)) {
        fprintf(stderr, "FAIL: bad gather-parity fixture header\n");
        return 1;
    }
    const size_t n_elem = (size_t) n_tokens * n_heads * d_head;
    std::vector<int64_t> row_ids;
    std::vector<float> exp_fp8, exp_f32, exp_q51;
    if (!br.read_vec(row_ids, (size_t) n_tokens * n_heads) ||
        !br.read_vec(exp_fp8, n_elem) ||
        !br.read_vec(exp_f32, n_elem) ||
        !br.read_vec(exp_q51, n_elem)) {
        fprintf(stderr, "FAIL: truncated gather-parity fixture\n");
        return 1;
    }

    nemochonk_ple_config cfg = aligner.cfg;
    cfg.ple_num_rows    = num_rows;
    cfg.ple_head_dim    = (int32_t) d_head;
    cfg.ple_ngram_heads = (int32_t) n_heads;
    cfg.d_mem           = (int32_t) (d_head * n_heads);
    cfg.has_weight_scale = true;
    cfg.ple_weight_scale = wscale;

    bool pass = true;
    std::vector<float> got(n_elem);

    // 1. Flat FP8 table
    {
        nemochonk_ple_table tbl;
        if (!tbl.load(fp8_table_path, cfg, wscale, err)) {
            fprintf(stderr, "FAIL: load FP8 table: %s\n", err.c_str());
            return 1;
        }
        for (uint32_t t = 0; t < n_tokens; ++t) {
            tbl.gather_token(row_ids.data() + (size_t) t * n_heads, (int32_t) n_heads, got.data() + (size_t) t * cfg.d_mem);
        }
        size_t idx = 0;
        const float d = max_abs_diff(got.data(), exp_fp8.data(), n_elem, &idx);
        printf("  FP8 gather:      max_abs_diff = %.9g (at %zu)  [tol == 0.0]\n", d, idx);
        if (d != 0.0f) {
            fprintf(stderr, "    got=%.9g exp=%.9g\n", got[idx], exp_fp8[idx]);
            pass = false;
        }
    }

    // 2. GGUF F32 table
    if (!gguf_f32_path.empty()) {
        nemochonk_ple_table tbl;
        if (!tbl.load(gguf_f32_path, cfg, 1.0f, err)) {
            fprintf(stderr, "FAIL: load GGUF F32 table: %s\n", err.c_str());
            return 1;
        }
        for (uint32_t t = 0; t < n_tokens; ++t) {
            tbl.gather_token(row_ids.data() + (size_t) t * n_heads, (int32_t) n_heads, got.data() + (size_t) t * cfg.d_mem);
        }
        size_t idx = 0;
        const float d = max_abs_diff(got.data(), exp_f32.data(), n_elem, &idx);
        printf("  GGUF F32 gather: max_abs_diff = %.9g (at %zu)  [tol == 0.0]\n", d, idx);
        if (d != 0.0f) pass = false;
    }

    // 3. GGUF Q5_1 table
    if (!gguf_q51_path.empty()) {
        nemochonk_ple_table tbl;
        if (!tbl.load(gguf_q51_path, cfg, 1.0f, err)) {
            fprintf(stderr, "FAIL: load GGUF Q5_1 table: %s\n", err.c_str());
            return 1;
        }
        for (uint32_t t = 0; t < n_tokens; ++t) {
            tbl.gather_token(row_ids.data() + (size_t) t * n_heads, (int32_t) n_heads, got.data() + (size_t) t * cfg.d_mem);
        }
        size_t idx = 0;
        const float d = max_abs_diff(got.data(), exp_q51.data(), n_elem, &idx);
        printf("  GGUF Q5_1 gather: max_abs_diff = %.9g (at %zu)  [tol < 1e-5]\n", d, idx);
        if (d >= 1e-5f) pass = false;
    }

    printf("gather-parity: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// ============================================================================
// Mode 3: reader-parity
// ============================================================================
// Fixture format (little-endian):
//   uint32 magic = 0x4E504C52 ("NPLR")
//   uint32 n_cases
//   For each case:
//     uint32 site_idx
//     uint32 n_tokens
//     uint32 conv_k
//     uint32 n_streams
//     uint32 d_model
//     uint32 d_mem
//     float  streams[n_streams * d_model * n_tokens]          (GGML [S, D * T])
//     float  ple_cur[d_mem * n_tokens]                        (GGML [M, T])
//     float  ple_conv_in[(n_tokens + conv_k - 1) * d_mem]     (GGML [T + K - 1, M])
//     float  exp_bf16[n_streams * d_model * n_tokens]
//     float  exp_fp32[n_streams * d_model * n_tokens]
static int run_reader_parity(const std::string & adapter_path, const std::string & fixture_path, bool use_gpu) {
    if (adapter_path.empty() || fixture_path.empty()) {
        fprintf(stderr, "reader-parity requires --adapter and --fixture\n");
        return 2;
    }

    ggml_backend_t backend = nullptr;
    if (use_gpu) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev) {
            fprintf(stderr, "FAIL: no GPU backend device found\n");
            return 1;
        }
        backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            fprintf(stderr, "FAIL: ggml_backend_dev_init(%s)\n", ggml_backend_dev_name(dev));
            return 1;
        }
        printf("  backend: %s (%s)\n", ggml_backend_name(backend), ggml_backend_dev_description(dev));
    } else {
        backend = ggml_backend_cpu_init();
        if (!backend) {
            fprintf(stderr, "FAIL: ggml_backend_cpu_init\n");
            return 1;
        }
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);

    nemochonk_ple_config cfg;
    std::vector<nemochonk_ple_site> sites;
    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
    std::string err;
    if (!nemochonk_ple_load_sites_for_test(adapter_path, buft, 1.0f, cfg, sites, ctxs, bufs, err)) {
        fprintf(stderr, "FAIL: load sites: %s\n", err.c_str());
        ggml_backend_free(backend);
        return 1;
    }

    bin_reader br(fixture_path);
    uint32_t magic = 0, n_cases = 0;
    if (!br.ok() || !br.read_val(magic) || (magic != 0x4E504C52u && magic != 0x4E504C53u) || !br.read_val(n_cases)) {
        fprintf(stderr, "FAIL: bad reader-parity fixture header\n");
        ggml_backend_free(backend);
        return 1;
    }
    const bool has_mask = (magic == 0x4E504C53u);

    bool pass = true;
    for (uint32_t c = 0; c < n_cases; ++c) {
        uint32_t site_idx = 0, n_tokens = 0, conv_k = 0, n_streams = 0, d_model = 0, d_mem = 0;
        if (!br.read_val(site_idx) || !br.read_val(n_tokens) || !br.read_val(conv_k) ||
            !br.read_val(n_streams) || !br.read_val(d_model) || !br.read_val(d_mem)) {
            fprintf(stderr, "FAIL: truncated reader case header %u\n", c);
            pass = false;
            break;
        }
        if (site_idx >= sites.size() || (int32_t) n_streams != cfg.num_streams ||
            (int32_t) d_model != cfg.d_model || (int32_t) d_mem != cfg.d_mem ||
            (int32_t) conv_k != cfg.conv_kernel_size) {
            fprintf(stderr, "FAIL: reader case %u shape mismatch\n", c);
            pass = false;
            break;
        }

        const size_t n_st = (size_t) n_streams * d_model * n_tokens;
        const size_t n_pc = (size_t) d_mem * n_tokens;
        const size_t n_cv = (size_t) (n_tokens + conv_k - 1) * d_mem;
        std::vector<float> streams_h, ple_cur_h, ple_cv_h, ple_valid_h, exp_bf16, exp_fp32;
        if (!br.read_vec(streams_h, n_st) || !br.read_vec(ple_cur_h, n_pc) ||
            !br.read_vec(ple_cv_h, n_cv) || (has_mask && !br.read_vec(ple_valid_h, n_tokens)) ||
            !br.read_vec(exp_bf16, n_st) || !br.read_vec(exp_fp32, n_st)) {
            fprintf(stderr, "FAIL: truncated reader case data %u\n", c);
            pass = false;
            break;
        }

        const size_t mem_size = ggml_tensor_overhead() * 128 + ggml_graph_overhead();
        std::vector<uint8_t> gmem(mem_size);
        ggml_init_params gp = { mem_size, gmem.data(), true };
        ggml_context * ctx0 = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph(ctx0);

        ggml_tensor * t_streams = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_streams, (int64_t) d_model * n_tokens);
        ggml_tensor * t_cur     = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, d_mem, n_tokens);
        ggml_tensor * t_cv      = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, (int64_t) n_tokens + conv_k - 1, d_mem, 1);
        ggml_tensor * t_valid   = nullptr;
        ggml_set_input(t_streams);
        ggml_set_input(t_cur);
        ggml_set_input(t_cv);
        if (has_mask) {
            t_valid = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
            ggml_set_input(t_valid);
        }

        ggml_tensor * out = nemochonk_ple_build_reader_graph(ctx0, gf, cfg, sites[site_idx], t_streams, t_cur, t_cv, t_valid);
        ggml_set_output(out);

        ggml_gallocr_t ga = ggml_gallocr_new(buft);
        if (!ggml_gallocr_reserve(ga, gf) || !ggml_gallocr_alloc_graph(ga, gf)) {
            fprintf(stderr, "FAIL: gallocr failed on case %u\n", c);
            ggml_gallocr_free(ga);
            ggml_free(ctx0);
            pass = false;
            break;
        }

        ggml_backend_tensor_set(t_streams, streams_h.data(), 0, n_st * sizeof(float));
        ggml_backend_tensor_set(t_cur,     ple_cur_h.data(), 0, n_pc * sizeof(float));
        ggml_backend_tensor_set(t_cv,      ple_cv_h.data(),  0, n_cv * sizeof(float));
        if (has_mask) {
            ggml_backend_tensor_set(t_valid, ple_valid_h.data(), 0, (size_t) n_tokens * sizeof(float));
        }

        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "FAIL: graph compute returned %d on case %u\n", (int) st, c);
            ggml_gallocr_free(ga);
            ggml_free(ctx0);
            pass = false;
            break;
        }

        std::vector<float> got(n_st);
        ggml_backend_tensor_get(out, got.data(), 0, n_st * sizeof(float));
        ggml_gallocr_free(ga);
        ggml_free(ctx0);

        size_t i_bf = 0, i_fp = 0;
        const float d_bf = max_abs_diff(got.data(), exp_bf16.data(), n_st, &i_bf);
        const float d_fp = max_abs_diff(got.data(), exp_fp32.data(), n_st, &i_fp);
        float d_mask = 0.0f;
        uint32_t n_masked = 0;
        if (has_mask) {
            const size_t stride_tok = (size_t) n_streams * d_model;
            for (uint32_t t = 0; t < n_tokens; ++t) {
                if (ple_valid_h[t] == 0.0f) {
                    ++n_masked;
                    const float dm = max_abs_diff(got.data() + t * stride_tok, streams_h.data() + t * stride_tok, stride_tok);
                    if (dm > d_mask) d_mask = dm;
                }
            }
        }
        const float fp32_tol = use_gpu ? 5e-4f : 1e-5f;
        const bool ok_mask = !has_mask || (d_mask == 0.0f);
        const bool ok_case = (d_bf < 2e-3f && d_fp < fp32_tol && ok_mask);
        printf("  case[%u] site=%u (avalon il=%d) T=%u%s:  vs_bf16=%.6g (<2e-3)  vs_fp32=%.6g (<%.0e)",
                c, site_idx, sites[site_idx].layer_idx, n_tokens, has_mask ? " [masked]" : "", d_bf, d_fp, fp32_tol);
        if (has_mask) {
            printf("  mask_id(%u)=%.6g (==0)", n_masked, d_mask);
        }
        printf("  [%s]\n", ok_case ? "OK" : "FAIL");
        if (!ok_case) {
            fprintf(stderr, "    bf16 diff at %zu: got=%.8g exp=%.8g\n", i_bf, got[i_bf], exp_bf16[i_bf]);
            fprintf(stderr, "    fp32 diff at %zu: got=%.8g exp=%.8g\n", i_fp, got[i_fp], exp_fp32[i_fp]);
            pass = false;
        }
    }

    ggml_backend_free(backend);
    printf("reader-parity: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// ============================================================================
// Helpers for Mode 4 & 5 (full synthetic NemoChonk inference)
// ============================================================================
static bool eval_seq_logits(
        llama_context * ctx,
        const int32_t * toks,
        int32_t n_toks,
        int32_t pos0,
        llama_seq_id seq_id,
        bool logits_all,
        std::vector<float> & out_logits,
        int32_t n_vocab) {
    llama_batch b = llama_batch_init(n_toks, 0, 1);
    for (int32_t i = 0; i < n_toks; ++i) {
        b.token[i]     = toks[i];
        b.pos[i]       = pos0 + i;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = seq_id;
        b.logits[i]    = (logits_all || i == n_toks - 1) ? 1 : 0;
    }
    b.n_tokens = n_toks;
    const int rc = llama_decode(ctx, b);
    if (rc != 0) {
        llama_batch_free(b);
        return false;
    }
    if (logits_all) {
        out_logits.resize((size_t) n_toks * n_vocab);
        for (int32_t i = 0; i < n_toks; ++i) {
            const float * l = llama_get_logits_ith(ctx, i);
            memcpy(out_logits.data() + (size_t) i * n_vocab, l, (size_t) n_vocab * sizeof(float));
        }
    } else {
        out_logits.resize((size_t) n_vocab);
        const float * l = llama_get_logits_ith(ctx, n_toks - 1);
        memcpy(out_logits.data(), l, (size_t) n_vocab * sizeof(float));
    }
    llama_batch_free(b);
    return true;
}

static bool load_prompts_bin(const std::string & path, std::vector<std::vector<int32_t>> & prompts) {
    bin_reader br(path);
    uint32_t magic = 0, n_p = 0;
    if (!br.ok() || !br.read_val(magic) || magic != 0x4E504C54u || !br.read_val(n_p)) {
        return false;
    }
    prompts.resize(n_p);
    for (uint32_t i = 0; i < n_p; ++i) {
        uint32_t len = 0;
        if (!br.read_val(len) || !br.read_vec(prompts[i], len)) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Mode 4: prefill-decode-parity
// ============================================================================
static int run_prefill_decode_parity(
        const std::string & model_path,
        const std::string & adapter_path,
        const std::string & table_path,
        const std::string & tokens_path,
        float scale = 1.0f) {
    if (model_path.empty() || adapter_path.empty() || table_path.empty() || tokens_path.empty()) {
        fprintf(stderr, "prefill-decode-parity requires --model, --adapter, --table, and --tokens\n");
        return 2;
    }

    std::vector<std::vector<int32_t>> prompts;
    if (!load_prompts_bin(tokens_path, prompts) || prompts.size() < 3 || prompts[0].size() < 32 || prompts[1].size() < 32) {
        fprintf(stderr, "FAIL: invalid tokens fixture: %s\n", tokens_path.c_str());
        return 1;
    }
    const auto & p0 = prompts[0];
    const auto & p1 = prompts[1];
    const auto & bogus = prompts[2];

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "FAIL: load model: %s\n", model_path.c_str());
        return 1;
    }
    if (scale >= 0.0f) {
        if (!llama_nemochonk_ple_load(model, adapter_path.c_str(), table_path.c_str(), scale, -1.0f)) {
            fprintf(stderr, "FAIL: attach PLE adapter\n");
            llama_model_free(model);
            return 1;
        }
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = 128;
    cp.n_ubatch = 64;
    cp.n_seq_max = 2;
    cp.n_rs_seq = 8;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "FAIL: init context\n");
        llama_model_free(model);
        return 1;
    }

    auto mem = llama_get_memory(ctx);
    bool pass = true;

    // A. Single 32-token prefill for p0
    std::vector<float> logits_full_0;
    llama_memory_clear(mem, true);
    if (!eval_seq_logits(ctx, p0.data(), 32, 0, 0, true, logits_full_0, n_vocab)) {
        fprintf(stderr, "FAIL: single prefill p0\n");
        pass = false;
    }

    // B. 28-token prefill + 4 single-token decodes
    llama_memory_clear(mem, true);
    std::vector<float> tmp, dec_logits((size_t) 4 * n_vocab);
    if (!eval_seq_logits(ctx, p0.data(), 28, 0, 0, false, tmp, n_vocab)) {
        fprintf(stderr, "FAIL: 28-tok prefill\n");
        pass = false;
    }
    for (int i = 0; i < 4; ++i) {
        if (!eval_seq_logits(ctx, &p0[28 + i], 1, 28 + i, 0, false, tmp, n_vocab)) {
            fprintf(stderr, "FAIL: decode step %d\n", i);
            pass = false;
        }
        memcpy(dec_logits.data() + (size_t) i * n_vocab, tmp.data(), (size_t) n_vocab * sizeof(float));
    }
    const float diff_pd = max_abs_diff(logits_full_0.data() + (size_t) 28 * n_vocab, dec_logits.data(), (size_t) 4 * n_vocab);
    printf("  (a) 32-prefill vs 28+4 decode:    max_abs_diff = %.6g  [tol < 1e-2]\n", diff_pd);
    if (diff_pd >= 1e-2f) pass = false;

    // C. Speculative rollback matching real DFlash2 verification:
    //    prefill 28, verify batch [accepted p0[28], bogus[0], bogus[1], bogus[2]] at pos 28..31,
    //    seq_rm(0, 29, -1) to reject the 3 bogus drafts, then decode p0[29..31] single-token-at-a-time.
    llama_memory_clear(mem, true);
    if (!eval_seq_logits(ctx, p0.data(), 28, 0, 0, false, tmp, n_vocab)) {
        fprintf(stderr, "FAIL: rollback 28-tok prefill\n");
        pass = false;
    }
    const int32_t verify_toks[4] = { p0[28], bogus[0], bogus[1], bogus[2] };
    if (!eval_seq_logits(ctx, verify_toks, 4, 28, 0, false, tmp, n_vocab)) {
        fprintf(stderr, "FAIL: verify batch\n");
        pass = false;
    }
    if (!llama_memory_seq_rm(mem, 0, 29, -1)) {
        fprintf(stderr, "FAIL: llama_memory_seq_rm(0, 29, -1) returned false\n");
        pass = false;
    }
    std::vector<float> rb_logits((size_t) 3 * n_vocab);
    for (int i = 0; i < 3; ++i) {
        if (!eval_seq_logits(ctx, &p0[29 + i], 1, 29 + i, 0, false, tmp, n_vocab)) {
            fprintf(stderr, "FAIL: rollback re-decode %d\n", i);
            pass = false;
        }
        memcpy(rb_logits.data() + (size_t) i * n_vocab, tmp.data(), (size_t) n_vocab * sizeof(float));
    }
    const float diff_rb = max_abs_diff(logits_full_0.data() + (size_t) 29 * n_vocab, rb_logits.data(), (size_t) 3 * n_vocab);
    const float diff_rb_vs_dec = max_abs_diff(dec_logits.data() + (size_t) n_vocab, rb_logits.data(), (size_t) 3 * n_vocab);
    printf("  (b) speculative rollback (seq_rm): vs_prefill=%.6g (<1e-2)  vs_28+4=%.6g (<1e-2)\n", diff_rb, diff_rb_vs_dec);
    if (diff_rb >= 1e-2f || diff_rb_vs_dec >= 1e-2f) pass = false;

    // D. Multi-seq batching (n_seqs=2) vs single-seq runs
    std::vector<float> logits_full_1;
    llama_memory_clear(mem, true);
    if (!eval_seq_logits(ctx, p1.data(), 32, 0, 0, true, logits_full_1, n_vocab)) {
        fprintf(stderr, "FAIL: single prefill p1\n");
        pass = false;
    }

    llama_memory_clear(mem, true);
    {
        // Prefill both seq 0 and seq 1 (first 28 tokens each) in one batch
        llama_batch b = llama_batch_init(56, 0, 1);
        for (int i = 0; i < 28; ++i) {
            b.token[i] = p0[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 0;
            b.token[28 + i] = p1[i]; b.pos[28 + i] = i; b.n_seq_id[28 + i] = 1; b.seq_id[28 + i][0] = 1; b.logits[28 + i] = 0;
        }
        b.n_tokens = 56;
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "FAIL: multi-seq prefill\n");
            pass = false;
        }
        llama_batch_free(b);

        // Decode 4 steps with both sequences batched together
        float max_ms = 0.0f;
        for (int i = 0; i < 4; ++i) {
            llama_batch bd = llama_batch_init(2, 0, 1);
            bd.token[0] = p0[28 + i]; bd.pos[0] = 28 + i; bd.n_seq_id[0] = 1; bd.seq_id[0][0] = 0; bd.logits[0] = 1;
            bd.token[1] = p1[28 + i]; bd.pos[1] = 28 + i; bd.n_seq_id[1] = 1; bd.seq_id[1][0] = 1; bd.logits[1] = 1;
            bd.n_tokens = 2;
            if (llama_decode(ctx, bd) != 0) {
                fprintf(stderr, "FAIL: multi-seq decode step %d\n", i);
                pass = false;
            }
            const float d0 = max_abs_diff(logits_full_0.data() + (size_t) (28 + i) * n_vocab, llama_get_logits_ith(ctx, 0), (size_t) n_vocab);
            const float d1 = max_abs_diff(logits_full_1.data() + (size_t) (28 + i) * n_vocab, llama_get_logits_ith(ctx, 1), (size_t) n_vocab);
            max_ms = std::max(max_ms, std::max(d0, d1));
            llama_batch_free(bd);
        }
        printf("  (c) multi-seq (n_seqs=2) batch:    max_abs_diff = %.6g  [tol < 1e-3]\n", max_ms);
        if (max_ms >= 1e-3f) pass = false;
    }

    llama_free(ctx);
    llama_model_free(model);
    printf("prefill-decode-parity: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// ============================================================================
// Mode 5: zero-scale-parity
// ============================================================================
static int run_zero_scale_parity(
        const std::string & model_path,
        const std::string & adapter_path,
        const std::string & table_path,
        const std::string & tokens_path) {
    if (model_path.empty() || adapter_path.empty() || table_path.empty() || tokens_path.empty()) {
        fprintf(stderr, "zero-scale-parity requires --model, --adapter, --table, and --tokens\n");
        return 2;
    }

    std::vector<std::vector<int32_t>> prompts;
    if (!load_prompts_bin(tokens_path, prompts) || prompts.empty() || prompts[0].size() < 32) {
        fprintf(stderr, "FAIL: invalid tokens fixture: %s\n", tokens_path.c_str());
        return 1;
    }
    const auto & p0 = prompts[0];

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;

    // 1. Baseline WITHOUT adapter
    std::vector<float> l_base;
    int32_t n_vocab = 0;
    {
        llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
        if (!model) {
            fprintf(stderr, "FAIL: load baseline model\n");
            return 1;
        }
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        llama_context * ctx = llama_init_from_model(model, cp);
        const bool ok = ctx && eval_seq_logits(ctx, p0.data(), 32, 0, 0, true, l_base, n_vocab);
        if (ctx) llama_free(ctx);
        llama_model_free(model);
        if (!ok) {
            fprintf(stderr, "FAIL: baseline decode\n");
            return 1;
        }
    }

    // 2. WITH adapter at scale=0.0f, then scale=1.0f
    std::vector<float> l_zero, l_one;
    {
        llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
        if (!model) {
            fprintf(stderr, "FAIL: load adapter model\n");
            return 1;
        }
        if (!llama_nemochonk_ple_load(model, adapter_path.c_str(), table_path.c_str(), 0.0f, -1.0f)) {
            fprintf(stderr, "FAIL: attach PLE adapter with scale=0.0\n");
            llama_model_free(model);
            return 1;
        }
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx || !eval_seq_logits(ctx, p0.data(), 32, 0, 0, true, l_zero, n_vocab)) {
            fprintf(stderr, "FAIL: zero-scale decode\n");
            if (ctx) llama_free(ctx);
            llama_model_free(model);
            return 1;
        }

        if (!llama_nemochonk_ple_set_scale(model, 1.0f)) {
            fprintf(stderr, "FAIL: set_scale(1.0)\n");
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        if (!eval_seq_logits(ctx, p0.data(), 32, 0, 0, true, l_one, n_vocab)) {
            fprintf(stderr, "FAIL: scale=1.0 decode\n");
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }
        llama_free(ctx);
        llama_model_free(model);
    }

    const float d_zero = max_abs_diff(l_base.data(), l_zero.data(), l_base.size());
    const float d_one  = max_abs_diff(l_base.data(), l_one.data(),  l_base.size());
    printf("  zero-scale (scale=0.0) vs baseline: max_abs_diff = %.9g  [tol == 0.0]\n", d_zero);
    printf("  active     (scale=1.0) vs baseline: max_abs_diff = %.9g  [tol > 1e-4]\n", d_one);

    const bool pass = (d_zero == 0.0f && d_one > 1e-4f);
    printf("zero-scale-parity: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

int main(int argc, char ** argv) {
    const std::string mode = get_arg(argc, argv, "--mode");
    llama_backend_init();

    int rc = 2;
    if (mode == "hash-parity") {
        rc = run_hash_parity(
                get_arg(argc, argv, "--adapter"),
                get_arg(argc, argv, "--tekken-vocab"),
                get_arg(argc, argv, "--fixture"));
    } else if (mode == "gather-parity") {
        rc = run_gather_parity(
                get_arg(argc, argv, "--adapter"),
                get_arg(argc, argv, "--fp8-table"),
                get_arg(argc, argv, "--gguf-f32"),
                get_arg(argc, argv, "--gguf-q51"),
                get_arg(argc, argv, "--fixture"));
    } else if (mode == "reader-parity") {
        rc = run_reader_parity(
                get_arg(argc, argv, "--adapter"),
                get_arg(argc, argv, "--fixture"),
                has_flag(argc, argv, "--gpu"));
    } else if (mode == "prefill-decode-parity") {
        const std::string sc = get_arg(argc, argv, "--scale", "1.0");
        rc = run_prefill_decode_parity(
                get_arg(argc, argv, "--model"),
                get_arg(argc, argv, "--adapter"),
                get_arg(argc, argv, "--table"),
                get_arg(argc, argv, "--tokens"),
                (float) atof(sc.c_str()));
    } else if (mode == "zero-scale-parity") {
        rc = run_zero_scale_parity(
                get_arg(argc, argv, "--model"),
                get_arg(argc, argv, "--adapter"),
                get_arg(argc, argv, "--table"),
                get_arg(argc, argv, "--tokens"));
    } else {
        fprintf(stderr, "Usage: %s --mode {hash-parity|gather-parity|reader-parity|prefill-decode-parity|zero-scale-parity} ...\n", argv[0]);
    }

    llama_backend_free();
    return rc;
}
