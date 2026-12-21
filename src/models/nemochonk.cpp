#include "models.h"
#include "nemochonk-ple.h"
#include "llama-ext.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-tp.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-pos-seq.h"
#include "../../ggml/src/ggml-backend-moe-cache.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <numeric>
#include <tuple>

// Mistral NemoChonk (hybrid gated-delta-net / MQA, wide-residual hyper-connection streams, latent MoE)
// ref: https://github.com/ggml-org/llama.cpp/pull/35028
//
// Port notes (Valinor):
//  - text only; the MTP head and the vision tower are not ported
//  - DSA: each MQA layer scores the cached cells with a lightning indexer (llama_memory_hybrid_idx's per-token
//    indexer key cache) and attends the top `indexer_top_k` (2048) of them. While the cache holds no more cells
//    than that the attention is dense and the indexer only writes its keys, which is exact
//  - TP is not supported (llm_arch_supports_sm_tensor)

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    // an MTP draft file carries the trunk's hyperparameters and one more block: attention + MoE
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    // an MTP draft file holds the MTP block alone (blk.<n_layer>): the trunk's tensors are in the target's file
    const bool draft = n_layer_nextn > 0;
    if (draft && !ml.load_mtp) {
        throw std::runtime_error("this is a NemoChonk MTP head: load it as the draft model of the main GGUF (--spec-type draft-mtp -md)");
    }

    if (!draft) {
        tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
        output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    } else {
        // the draft takes the target's embeddings and LM head (llama_model_share_mtp_io): the same tensors the target
        // uses, so no second 1.5 GB copy of each in memory and the draft's logits are the target's head applied to its
        // own hidden state. LLAMA_NEMOCHONK_MTP_OWN_IO=1 keeps the file's own copies (a file without them always shares)
        static const bool own_io = getenv("LLAMA_NEMOCHONK_MTP_OWN_IO") && atoi(getenv("LLAMA_NEMOCHONK_MTP_OWN_IO")) != 0;
        const int io_flags = TENSOR_NOT_REQUIRED | (own_io ? 0 : TENSOR_SKIP);
        tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, io_flags);
        int64_t n_vocab_out = n_vocab;
        if (ml.get_tensor_meta("d2t")) {
            n_vocab_out = ml.get_tensor_meta("d2t")->ne[0];
            d2t = create_tensor(tn(LLM_TENSOR_D2T), {n_vocab_out}, 0);
        }
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab_out}, d2t ? 0 : io_flags);
    }

    for (int i = draft ? n_layer : 0; i < n_layer_all; ++i) {
        auto & l = layers[i];

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, 0);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, 0);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, 0);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, 0);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, 0);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, 0);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, 0);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, 0);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, 0);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, 0);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, 0);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, 0);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, 0);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, 0);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, 0);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, 0);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!draft) {
                l.hc_moe_read  = create_tensor(tn(LLM_TENSOR_HC_MOE_READ,      "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, 0);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, 0);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, 0);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, 0);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, 0);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, 0);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, 0);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

// the cells of the indexer key cache that this ubatch's keys are written to (its slots are its own: llama_memory_hybrid_idx)
class llama_model_nemochonk::llm_graph_input_idx : public llm_graph_input_i {
public:
    explicit llm_graph_input_idx(const llama_memory_hybrid_idx_context * mctx, bool pos_mode) : mctx(mctx), pos_mode(pos_mode) {}
    virtual ~llm_graph_input_idx() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        if (cell_pos && cell_pos->view_src == nullptr) {
            mctx->set_input_cell_pos(cell_pos);
        }
        if (tok_pos) {
            static_assert(sizeof(llama_pos) == sizeof(int32_t), "llama_pos is 32 bits");
            if (mctx->cell_pos_has_seq()) {
                std::vector<int32_t> packed(ubatch->n_tokens);
                for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
                    const llama_seq_id s = (ubatch->seq_id && ubatch->seq_id[i]) ? ubatch->seq_id[i][0] : 0;
                    const llama_pos    p = ubatch->pos[i];
                    packed[i] = (p >= 0 && p <= GGML_POS_SEQ_POS_MASK && s >= 0 && s < GGML_POS_SEQ_MAX)
                        ? (int32_t) (((1u << s) << GGML_POS_SEQ_SHIFT) | (uint32_t) p)
                        : -1;
                }
                ggml_backend_tensor_set(tok_pos, packed.data(), 0, packed.size() * sizeof(int32_t));
            } else {
                ggml_backend_tensor_set(tok_pos, ubatch->pos, 0, (size_t) ubatch->n_tokens * sizeof(int32_t));
            }
        }
        if (dummy_score) {
            std::vector<float> zeros((size_t) ubatch->n_tokens, 0.0f);
            ggml_backend_tensor_set(dummy_score, zeros.data(), 0, zeros.size() * sizeof(float));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        if (mctx->get_idx() == nullptr || k_idxs->ne[0] != (int64_t) params.ubatch.n_tokens) {
            return false;
        }
        static const bool pos_env = !getenv("LLAMA_NEMOCHONK_POS_MODE") || atoi(getenv("LLAMA_NEMOCHONK_POS_MODE")) != 0;
        const bool want_pos = pos_env && mctx->kpool_pos_mode(params.ubatch) &&
                              (params.cparams.n_seq_max == 1 || mctx->cell_pos_has_seq());
        if (want_pos != pos_mode) {
            return false;
        }
        if (pos_mode) {
            return cell_pos != nullptr && cell_pos->ne[0] == mctx->get_idx()->get_n_kv() &&
                   tok_pos != nullptr && tok_pos->ne[0] == (int64_t) params.ubatch.n_tokens;
        }
        return true;
    }

    ggml_tensor * k_idxs      = nullptr; // I64 [n_tokens]
    ggml_tensor * cell_pos    = nullptr; // I32 [n_kv] (view of device cell_pos_dev in pos_mode)
    ggml_tensor * tok_pos     = nullptr; // I32 [n_tokens]
    ggml_tensor * dummy_score = nullptr; // F32 [1, n_tokens] (zeros for ggml_qsa_select kpool=1)

    const llama_memory_hybrid_idx_context * mctx;
    bool pos_mode = false;
};

llama_model_nemochonk::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft != (hparams.n_layer_nextn > 0)) {
        throw std::runtime_error("NemoChonk MTP: the draft head and its context type do not match (the head is a separate draft GGUF)");
    }
    auto * inp = build_inp_mem_hybrid();
    // nemochonk always builds llama_memory_hybrid_idx, so this downcast is safe; the indexer cache inside it is
    // absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);
    if (mctx_hyb->get_idx() != nullptr) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                    "the indexer cache is a side buffer over the attention cells: same n_kv");
        static const bool pos_env = !getenv("LLAMA_NEMOCHONK_POS_MODE") || atoi(getenv("LLAMA_NEMOCHONK_POS_MODE")) != 0;
        const bool pos_mode = pos_env && mctx_hyb->kpool_pos_mode(ubatch) &&
                              (cparams.n_seq_max == 1 || mctx_hyb->cell_pos_has_seq());
        auto idx = std::make_unique<llm_graph_input_idx>(mctx_hyb, pos_mode);
        idx->k_idxs = mctx_hyb->get_idx()->build_input_k_idxs(ctx0, ubatch);
        if (pos_mode) {
            ggml_tensor * cell_pos_dev = mctx_hyb->get_cell_pos_dev();
            if (cell_pos_dev) {
                idx->cell_pos = ggml_view_1d(ctx0, cell_pos_dev, mctx_hyb->get_idx()->get_n_kv(), 0);
            } else {
                idx->cell_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, mctx_hyb->get_idx()->get_n_kv());
                ggml_set_input(idx->cell_pos);
                ggml_build_forward_expand(gf, idx->cell_pos);
            }
            idx->tok_pos     = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
            idx->dummy_score = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
            ggml_set_input(idx->tok_pos);
            ggml_set_input(idx->dummy_score);
            ggml_build_forward_expand(gf, idx->tok_pos);
            ggml_build_forward_expand(gf, idx->dummy_score);
        }
        inp_idx = (llm_graph_input_idx *) res->add_input(std::move(idx));
    }
    auto * ids = build_inp_out_ids();
    ggml_tensor * x;
    if (draft) {
        // narrows to the output rows itself, ahead of its MoE
        x = build_mtp(inp, ids);
    } else {
        x = build_trunk(inp);
        if (crop_before_nextn(ids)) {
            x = ggml_get_rows(ctx0, x, ids);
        }
    }
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    if (model.output) {
        res->t_logits = build_lora_mm(model.output, x);
        if (model.d2t && res->t_logits->op == GGML_OP_MUL_MAT) {
            ggml_set_name(res->t_logits, "mtp_head_cut");
        }
        if (model.d2t) {
            if (draft && can_skip_d2t_scatter()) {
                // Backend pure top-k runs directly on the cut draft vocabulary (4x smaller); llama_context::synchronize()
                // maps the k winning candidate IDs through d2t_map on the host.
                res->t_logits_d2t = model.d2t;
            } else {
                // cut draft head: scatter the n_draft_vocab logits to the full target vocabulary, -inf elsewhere
                const int64_t n_draft_vocab = res->t_logits->ne[0];
                const int64_t n_outputs     = res->t_logits->ne[1];
                const int64_t n_vocab_full  = (int64_t) model.vocab.n_tokens();

                GGML_ASSERT(model.d2t->type == GGML_TYPE_I64);
                GGML_ASSERT(model.d2t->ne[0] == n_draft_vocab);

                ggml_tensor * full = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab_full, n_outputs), -INFINITY);
                ggml_tensor * scat = ggml_set_rows(ctx0, full,
                        ggml_reshape_3d(ctx0, res->t_logits, 1, n_draft_vocab, n_outputs),
                        ggml_reshape_3d(ctx0, model.d2t,     n_draft_vocab, 1, 1));
                res->t_logits = ggml_reshape_2d(ctx0, scat, n_vocab_full, n_outputs);
            }
        }
    } else {
        // a draft built alone, for --fit to measure it before the target's LM head exists (llama_model_share_mtp_io)
        res->t_logits = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, (int64_t) model.vocab.n_tokens(), x->ne[1]);
        ggml_set_input(res->t_logits);
    }
    cb(res->t_logits, "result_output", -1);
    ggml_build_forward_expand(gf, res->t_logits);
}

// The MTP draft head. Its inputs are the next token's embedding and the target's last hidden state (the normed output that
// feeds the LM head; for the following draft steps, its own). One attention + MoE block, no hyper-connection streams:
//   x = eh_proj [norm_e(embd); norm_h(h)];  r = x + attn(attn_norm(x));  out = shared_head_norm(r + moe(ffn_norm(r), routed(x)))
// The routed experts read the block input x, normed, where the trunk's read the stream that entered the block.
ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp, ggml_tensor * ids) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    GGML_ASSERT(l.nextn.eh_proj && l.nextn.enorm && l.nextn.hnorm && l.nextn.shared_head_norm &&
                "NemoChonk MTP block missing, load the MTP head as the draft model");

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(input->tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(input->embd);
    input->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->h);
    // the target's rows are copied on the device when the draft context has their source (llama_set_mtp_h_from), else the
    // host fills h from the batch
    input->h_src = cparams.mtp_h_src;
    input->h_dev = input->h_src && (input->h_src->src || input->h_src->host);
    if (input->h_dev) {
        cb(input->h, "mtp_h_input_dev", -1);
    } else {
        ggml_set_name(input->h, "mtp_h_input");
    }

    ggml_tensor * e;
    input->use_embd = ubatch.token ? 0 : 1;
    if (!ubatch.token) {
        e = input->embd;
    } else if (model.tok_embd) {
        e = ggml_get_rows(ctx0, model.tok_embd, input->tokens);
    } else {
        // built alone for --fit: the target's embedding rows stand in, as an input of their shape
        e = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(e);
    }
    cb(e, "mtp_tok_embd", il);
    ggml_tensor * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    cb(x, "mtp_eh_proj", il);

    ggml_tensor * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "attn_norm", il);
    ggml_tensor * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il));
    cb(residual, "mtp_attn_out", il);

    // the attention above wrote every token's keys; only the output rows go through the MoE when nothing reads the others
    if (crop_before_nextn(ids)) {
        residual = ggml_get_rows(ctx0, residual, ids);
        x        = ggml_get_rows(ctx0, x, ids);
    }

    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    cb(cur, "mtp_ffn_out", il);

    cur = build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "h_nextn", -1);
    return cur;
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    auto * x = build_inp_embd(model.tok_embd);

    // n_stream copies of the embedding: [n_stream, n_embd*n_tokens]
    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);

    // read: weighted sum of the streams, then RMS norm
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    // write: mix the streams and add the sublayer output with per-stream weights
    // put (w * u) first so DFS places mul_mat(w, u), mul_mat(mix, streams), add consecutively for single-kernel fusion
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, build_lora_mm(w, u), build_lora_mm(mix, streams));
    };

    static const bool shortcut_hoist_env = !getenv("LLAMA_NEMOCHONK_SHORTCUT_HOIST") ||
            atoi(getenv("LLAMA_NEMOCHONK_SHORTCUT_HOIST")) != 0;
    const auto & nc = static_cast<const llama_model_nemochonk &>(model);

    // Optional portable Qwen4 PLE adapter: single shared input window [d_mem, n_seq_tokens + k - 1, n_seqs]
    ggml_tensor * ple_cur     = nullptr;
    ggml_tensor * ple_conv_in = nullptr;
    ggml_tensor * ple_valid   = nullptr;
    const bool use_ple = nc.ple && nc.ple->ready() && ubatch.equal_seqs();
    if (use_ple) {
        const auto & pcfg = nc.ple->aligner->cfg;
        const int64_t M       = pcfg.d_mem;
        const int64_t hist    = pcfg.conv_kernel_size - 1;
        const int64_t t_seq   = ubatch.n_seq_tokens;
        const int64_t s_count = ubatch.n_seqs;
        GGML_ASSERT(t_seq * s_count == n_tokens);

        ggml_tensor * ple_win = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, M, t_seq + hist, s_count);
        ggml_set_input(ple_win);
        ggml_set_name(ple_win, "nemochonk_ple_win");
        if (pcfg.mask_special_tokens) {
            ple_valid = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
            ggml_set_input(ple_valid);
            ggml_set_name(ple_valid, "nemochonk_ple_valid");
        }
        const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);
        res->add_input(nemochonk_ple_make_graph_input(nc, mctx_hyb ? mctx_hyb->get_attn() : nullptr, ple_win, ple_valid));

        ggml_tensor * ple_view = ggml_view_3d(ctx0, ple_win, M, t_seq, s_count,
                ple_win->nb[1], ple_win->nb[2], hist * ple_win->nb[1]);
        ple_cur = ggml_reshape_2d(ctx0, s_count == 1 ? ple_view : ggml_cont(ctx0, ple_view), M, n_tokens);
        ple_conv_in = ggml_cont(ctx0, ggml_transpose(ctx0, ple_win));
        ggml_build_forward_expand(gf, ple_cur);
        ggml_build_forward_expand(gf, ple_conv_in);
    }

    auto emit_tap = [&](ggml_tensor * t, int il_tap) {
        const int64_t tail = cparams.embeddings_layer_inp_tail;
        ggml_tensor * src = t;
        if (tail > 0 && tail < t->ne[1]) {
            src = ggml_view_2d(ctx0, t, t->ne[0], tail, t->nb[1], (t->ne[1] - tail) * t->nb[1]);
        }
        res->t_layer_inp[il_tap] = ggml_cont(ctx0, src);
        cb(res->t_layer_inp[il_tap], "layer_inp", il_tap);
        ggml_build_forward_expand(gf, res->t_layer_inp[il_tap]);
    };

    bool any_recr = false;
    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        const bool tap = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];
        ggml_tensor * cur = nullptr;
        if (tap && cparams.embeddings_layer_inp_pre_norm) {
            // DSpine target tap point: exact post_wres_read (PRE-attn_norm), matching
            // PyTorch layer.attention_connection.reader hook in training 1:1.
            auto * sum_2d = ggml_reshape_2d(ctx0, build_lora_mm(l.hc_attn_read, streams), n_embd, n_tokens);
            emit_tap(sum_2d, il);
            cur = build_norm(sum_2d, l.attn_norm, nullptr, LLM_NORM_RMS, il);
        } else {
            cur = read(l.hc_attn_read, l.attn_norm, il);
        }
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
        if (shortcut) {
            // Queue shortcut right after cur so ggml-cuda fuses both 3-stream reads into wres_read2_rms_norm.
            ggml_build_forward_expand(gf, shortcut);
        }
        // DFlash2 "block_readout" target tap: post-attn_norm readout entering block il (which is the
        // exact post-block readout after block il - 1, matching target_layer_ids + 1 = [1, 11, 20, 30]).
        // Emitted via ggml_cont after both reads are queued so wres_read2_rms_norm stays 100% fused!
        if (tap && !cparams.embeddings_layer_inp_pre_norm) {
            emit_tap(cur, il);
        }
        // Opt-in Shortcut-MoE Hoist (LLAMA_NEMOCHONK_SHORTCUT_HOIST=1, decode <= 64)
        // and WP 4.3 Prefill Routing Hoist (LLAMA_NEMOCHONK_PREFILL_HOIST=1, prefill > 64):
        // Because shortcut reads the block input (independent of GDP/MQA), hoist routing + latent_down
        // ahead of GDP/MQA so async D2H of ids completes before the mixer finishes!
        static const bool prefill_hoist_env = getenv("LLAMA_NEMOCHONK_PREFILL_HOIST") &&
                atoi(getenv("LLAMA_NEMOCHONK_PREFILL_HOIST")) != 0;
        ggml_tensor * hoisted_down    = nullptr;
        ggml_tensor * hoisted_weights = nullptr;
        ggml_tensor * hoisted_latent  = nullptr;
        ggml_tensor * hoisted_ids     = nullptr;
        const bool do_hoist = shortcut_hoist_env && shortcut != nullptr && l.ffn_norm != nullptr &&
                n_tokens <= 64 && !nc.tp_exp_map() && !nc.hot_layer(il) &&
                cparams.moe_cache_mode != LLAMA_MOE_CACHE_MODE_OFF;
        const bool do_prefill_hoist = prefill_hoist_env && !do_hoist && shortcut != nullptr && l.ffn_norm != nullptr &&
                n_tokens > 64 && !nc.tp_exp_map() && !nc.hot_layer(il) &&
                cparams.moe_cache_mode != LLAMA_MOE_CACHE_MODE_OFF;
        if (do_hoist) {
            build_moe_routed_begin(shortcut, il, &hoisted_down, &hoisted_weights);
        } else if (do_prefill_hoist) {
            build_moe_prefill_hoist_begin(shortcut, il, &hoisted_latent, &hoisted_ids, &hoisted_weights);
        }
        if (hparams.is_recr(il)) {
            any_recr = true;
            cur = llama_tp_wrap(ctx0, build_gdp(inp->get_recr(), cur, il), n_tokens);
        } else {
            cur = llama_tp_wrap(ctx0, build_mqa(inp, cur, il), n_tokens);
        }
        write(l.hc_attn_mix, l.hc_attn_write, cur);
        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (do_hoist) {
                cur = build_moe_routed_finish(cur, hoisted_down, hoisted_weights, il);
            } else if (do_prefill_hoist) {
                cur = build_moe_prefill_hoist_finish(cur, hoisted_latent, hoisted_ids, hoisted_weights, il);
            } else if (shortcut) {
                cur = build_moe(cur, shortcut, il);
            } else {
                cur = llama_tp_wrap(ctx0, build_ffn(cur,
                        l.ffn_up,   nullptr, nullptr,
                        nullptr,    nullptr, nullptr,
                        l.ffn_down, nullptr, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il), n_tokens);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        if (use_ple) {
            const int site_idx = nc.ple->site_for_layer(il);
            if (site_idx >= 0) {
                streams = nemochonk_ple_build_reader_graph(
                        ctx0, gf, nc.ple->aligner->cfg, nc.ple->sites[(size_t) site_idx],
                        streams, ple_cur, ple_conv_in, ple_valid);
                cb(streams, "ple_reader_out", il);
            }
        }
        cb(streams, "l_out", il);
    }
    if (!any_recr) {
        ggml_build_forward_expand(gf, inp->get_recr()->s_copy);
        if (inp->get_recr()->s_copy_s) {
            ggml_build_forward_expand(gf, inp->get_recr()->s_copy_s);
        }
        if (inp->get_recr()->gdn_ctl) {
            ggml_build_forward_expand(gf, inp->get_recr()->gdn_ctl);
        }
    }
    auto * final_h = read(model.hc_head_read, model.output_norm, -1);
    if ((size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer]) {
        emit_tap(final_h, n_layer);
    }
    return final_h;
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    // Emit wq, wk, wv consecutively on the same input x so ggml-cuda's mmvq_multi fuses all 3 into 1 launch
    auto * q_mm = build_lora_mm(l.wq, x);
    auto * k_mm = build_lora_mm(l.wk, x);
    auto * v_mm = build_lora_mm(l.wv, x);
    ggml_build_forward_expand(gf, q_mm);
    ggml_build_forward_expand(gf, k_mm);
    ggml_build_forward_expand(gf, v_mm);
    auto * q = ggml_reshape_3d(ctx0, q_mm, n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, k_mm, n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, v_mm, n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    cb(q, "Qcur", il);
    cb(k, "Kcur", il);
    cb(v, "Vcur", il);
    // no RoPE; the indexer writes this token's key into its cache, then (once the cache is longer than top_k) limits
    // the attention to the cells it selects
    ggml_tensor * top_k = nullptr;
    ggml_tensor * mask = build_indexer_mask(inp, x, il, &top_k);
    if (!mask && !top_k) {
        return build_attn(inp->get_attn(), l.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il);
    }
    return build_attn_masked(inp->get_attn(), l.wo, q, k, v, mask, top_k, 1.0f/sqrtf(n_embd_head_k), il);
}

// DSA (ref: the PR's build_indexer_mask). The indexer reads the same normed block input as q/k/v:
//   key    = LayerNorm(indexer_attn_k x), one head of indexer_head_size, cached for every token
//   query  = indexer_attn_q_b LayerNorm(x), indexer_n_head heads
//   weight = indexer_proj x / sqrt(head_size * n_head)
//   score  = sum_h weight_h * relu(q_h . key)      (ggml_lightning_indexer, masked by the attention's own mask)
// and the attention keeps the indexer_top_k best cells of each query
ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il, ggml_tensor ** top_k_out) {
    if (!inp_idx) {
        return nullptr;
    }

    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const int64_t dim   = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    cb(k, "indexer_k", il);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, inp_idx->k_idxs, il));

    // up to indexer_top_k cells every cell is selected: dense attention gives the same result
    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il); // [dim, 1, n_kv, streams]
    const int64_t streams = keys->ne[3];
    const int64_t tokens  = n_tokens / streams;

    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    cb(q, "indexer_q", il);
    // the weights are pre-scaled: no scaling pass over the [n_kv, tokens] scores
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf((float) (dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);
    cb(weights, "indexer_weights", il);

    const bool use_pos = inp_idx->pos_mode && cparams.fused_lid && cparams.flash_attn && streams == 1;
    ggml_tensor * top_k = nullptr;
    if (use_pos) {
        // Position-based DSA: reads GPU cell_pos_dev (<= 1 MiB at 262k) + tok_pos (4 KB) instead of copying the dense
        // [n_kv, n_tokens] kq_mask (256-512 MiB) to GPU. Scale q_chunk with n_kv so [n_kv, q_chunk] F32 score stays <= 64 MiB
        // while avoiding O(N^2) ggml_concat overhead at 2K-32K prefill depths.
        const int64_t n_kv_idx = cache->get_n_kv();
        const int64_t q_chunk  = n_kv_idx <= 16384 ? 2048 : (n_kv_idx <= 32768 ? 1024 : (n_kv_idx <= 65536 ? 512 : (n_kv_idx <= 131072 ? 256 : 128)));
        if (tokens <= q_chunk) {
            ggml_tensor * score = ggml_lightning_indexer_pos(ctx0, q, keys, weights, inp_idx->cell_pos, inp_idx->tok_pos);
            cb(score, "indexer_score", il);
            res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score, il});
            top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, hparams.indexer_top_k));
            cb(top_k, "indexer_top_k", il);
        } else {
            for (int64_t c0 = 0; c0 < tokens; c0 += q_chunk) {
                const int64_t nc = std::min<int64_t>(q_chunk, tokens - c0);
                ggml_tensor * q_c  = ggml_view_4d(ctx0, q, dim, heads, nc, 1, q->nb[1], q->nb[2], q->nb[3], c0 * q->nb[2]);
                ggml_tensor * w_c  = ggml_view_4d(ctx0, weights, heads, nc, 1, 1, weights->nb[1], weights->nb[2], weights->nb[3], c0 * weights->nb[1]);
                ggml_tensor * tp_c = ggml_view_1d(ctx0, inp_idx->tok_pos, nc, c0 * sizeof(int32_t));
                ggml_tensor * score_c = ggml_lightning_indexer_pos(ctx0, q_c, keys, w_c, inp_idx->cell_pos, tp_c);
                res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score_c, il});
                ggml_tensor * top_k_c = ggml_cont(ctx0, ggml_top_k(ctx0, score_c, hparams.indexer_top_k));
                top_k = top_k ? ggml_concat(ctx0, top_k, top_k_c, 1) : top_k_c;
                ggml_build_forward_expand(gf, top_k);
            }
            cb(top_k, "indexer_top_k", il);
        }
        if (top_k_out) {
            *top_k_out = ggml_reshape_2d(ctx0, top_k, hparams.indexer_top_k, n_tokens);
            return nullptr; // signal build_attn_masked to compute mask_sel via ggml_qsa_select(cell_pos, tok_pos)
        }
    }

    ggml_tensor * mask = inp->get_attn()->get_kq_mask();
    if (streams > 1 && mask->ne[3] == 1 && mask->ne[1] == tokens * streams) {
        mask = ggml_reshape_4d(ctx0, mask, mask->ne[0], tokens, 1, streams);
    }
    if (!top_k) {
        const int64_t n_kv_fb = cache->get_n_kv();
        const int64_t q_chunk = n_kv_fb <= 16384 ? 2048 : (n_kv_fb <= 32768 ? 1024 : (n_kv_fb <= 65536 ? 512 : (n_kv_fb <= 131072 ? 256 : 128)));
        if (cparams.fused_lid && tokens > q_chunk) {
            // Chunk fallback fused indexer so [n_kv, nc, 1, streams] F32 score stays bounded at long context
            ggml_tensor * mask_f16 = mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16);
            for (int64_t c0 = 0; c0 < tokens; c0 += q_chunk) {
                const int64_t nc = std::min<int64_t>(q_chunk, tokens - c0);
                ggml_tensor * q_c = ggml_view_4d(ctx0, q, dim, heads, nc, streams, q->nb[1], q->nb[2], q->nb[3], c0 * q->nb[2]);
                ggml_tensor * w_c = ggml_view_4d(ctx0, weights, heads, nc, 1, streams, weights->nb[1], weights->nb[2], weights->nb[3], c0 * weights->nb[1]);
                ggml_tensor * m_c = ggml_view_4d(ctx0, mask_f16, mask_f16->ne[0], nc, mask_f16->ne[2], mask_f16->ne[3],
                        mask_f16->nb[1], mask_f16->nb[2], mask_f16->nb[3], c0 * mask_f16->nb[1]);
                ggml_tensor * score_c = ggml_lightning_indexer(ctx0, q_c, keys, w_c, m_c);
                res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score_c, il});
                ggml_tensor * top_k_c = ggml_cont(ctx0, ggml_top_k(ctx0, score_c, hparams.indexer_top_k));
                top_k = top_k ? ggml_concat(ctx0, top_k, top_k_c, 1) : top_k_c;
                ggml_build_forward_expand(gf, top_k);
            }
            cb(top_k, "indexer_top_k", il);
        } else {
            ggml_tensor * score = nullptr;
            if (cparams.fused_lid) {
                score = ggml_lightning_indexer(ctx0, q, keys, weights, mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
                cb(score, "indexer_score", il);
                res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score, il});
            } else {
                // the backend has no fused indexer: relu(q.k) * weight summed over the heads, then the mask
                auto * qp = ggml_permute(ctx0, q,    0, 2, 1, 3); // [dim, tokens, heads, streams]
                auto * kp = ggml_permute(ctx0, keys, 0, 2, 1, 3); // [dim, n_kv, 1, streams]
                auto * kq = ggml_mul_mat(ctx0, kp, qp);           // [n_kv, tokens, heads, streams]
                kq = ggml_cont(ctx0, ggml_permute(ctx0, kq, 2, 1, 0, 3)); // [heads, tokens, n_kv, streams]
                score = ggml_mul(ctx0, ggml_relu(ctx0, kq), weights);
                score = ggml_sum_rows(ctx0, score);
                score = ggml_cont(ctx0, ggml_permute(ctx0, score, 2, 1, 0, 3)); // [n_kv, tokens, 1, streams]
                score = ggml_add(ctx0, score, mask->type == GGML_TYPE_F32 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F32));
                cb(score, "indexer_score", il);
            }

            top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, hparams.indexer_top_k)); // [top_k, tokens, 1, streams]
            cb(top_k, "indexer_top_k", il);
        }
    }
    static const bool sparse_gather = !getenv("LLAMA_NEMOCHONK_SPARSE_GATHER") || atoi(getenv("LLAMA_NEMOCHONK_SPARSE_GATHER")) != 0;
    if (sparse_gather && top_k_out && cparams.flash_attn && streams == 1 && mask->ne[2] * mask->ne[3] == 1 &&
            (n_tokens <= 8 || 4 * n_tokens * hparams.indexer_top_k < cache->get_n_kv())) {
        *top_k_out = ggml_reshape_2d(ctx0, top_k, hparams.indexer_top_k, n_tokens);
        return mask; // pass base causal mask so build_attn_masked gathers exact visibility for selected cells
    }
    return build_top_k_mask(mask, top_k, il);
}

// the attention mask with every cell outside the selection at -inf (the causal mask is kept: a selected cell that the
// mask hides stays hidden, which is what happens to the -inf scores picked when fewer than top_k cells are visible)
ggml_tensor * llama_model_nemochonk::graph::build_top_k_mask(ggml_tensor * kq_mask, ggml_tensor * top_k, int il) {
    GGML_ASSERT(kq_mask && top_k);

    ggml_tensor * all = ggml_fill(ctx0, kq_mask, -INFINITY);
    all = ggml_view_4d(ctx0, all, 1, all->ne[0], all->ne[1], all->ne[3], all->nb[0], all->nb[1], all->nb[2], 0);

    ggml_tensor * rows = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1,
            top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, kq_mask->type, 1, rows->ne[0], rows->ne[1], rows->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    ggml_tensor * sel = ggml_set_rows(ctx0, all, zeros, rows);
    sel = ggml_view_4d(ctx0, sel, sel->ne[1], sel->ne[2], 1, sel->ne[3], sel->nb[2], sel->nb[3], sel->nb[3], 0);

    sel = ggml_add(ctx0, sel, kq_mask);
    cb(sel, "kq_mask_top_k", il);
    return sel;
}

// build_attn (llama-graph.cpp) with either a dense top-k mask or sparse gathered KV cells (top_k != nullptr)
ggml_tensor * llama_model_nemochonk::graph::build_attn_masked(
        llm_graph_input_attn_kv * inp, ggml_tensor * wo, ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur,
        ggml_tensor * mask, ggml_tensor * top_k, float kq_scale, int il) {
    if (inp->self_k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot);
    }
    if (inp->self_v_rot) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot);
    }

    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;
    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, inp->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, inp->get_v_idxs(), il));

    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = nullptr;
    if (top_k) {
        // Sparse gathered FlashAttention over only the indexer_top_k selected cells per query (O(top_k) instead of O(n_kv)).
        // For prefill batches (n_q > 16), chunk into 16-query slices so k_sel/v_sel stay <= 32 MiB total.
        const int64_t n_sel = top_k->ne[0];
        const int64_t n_q   = top_k->ne[1];
        const bool prefer_dense = !mask && inp_idx && inp_idx->pos_mode && n_q > 8 && 4 * n_q * n_sel >= k->ne[2];
        if (prefer_dense) {
            // Prefill: chunked dense FlashAttention via pos_mode GGML_QSA_SELECT_DENSE (zero kq_mask copy,
            // avoids O(n_q * 2048) scattered KV row gathers). Copy chunk 0's tiny output via ggml_dup so chunk 0's
            // FLASH_ATTN_EXT split-KV workspace (~128-256 MiB at 262k) is freed before chunk 1 allocates its own.
            // Scale c_dense with n_kv so F16 mask stays <= 32 MiB while avoiding O(N^2) concat_cont & tiny FA launches!
            const int64_t n_kv_d  = k->ne[2];
            const int64_t c_dense = n_kv_d <= 16384 ? 2048 : (n_kv_d <= 32768 ? 1024 : (n_kv_d <= 65536 ? 512 : (n_kv_d <= 131072 ? 256 : 64)));
            for (int64_t c0 = 0; c0 < n_q; c0 += c_dense) {
                const int64_t nc = std::min<int64_t>(c_dense, n_q - c0);
                ggml_tensor * q_c    = ggml_view_3d(ctx0, q_cur, q_cur->ne[0], q_cur->ne[1], nc, q_cur->nb[1], q_cur->nb[2], c0 * q_cur->nb[2]);
                ggml_tensor * tk_c   = ggml_view_2d(ctx0, top_k, n_sel, nc, top_k->nb[1], c0 * top_k->nb[1]);
                ggml_tensor * tp_c   = ggml_view_1d(ctx0, inp_idx->tok_pos, nc, c0 * sizeof(int32_t));
                ggml_tensor * sc_c   = ggml_view_2d(ctx0, inp_idx->dummy_score, 1, nc, inp_idx->dummy_score->nb[1], c0 * inp_idx->dummy_score->nb[1]);
                ggml_tensor * mask_c = ggml_qsa_select(ctx0, tk_c, sc_c, inp_idx->cell_pos, tp_c, 1, GGML_QSA_SELECT_DENSE);
                ggml_tensor * cur_c  = build_attn_mha(q_c, k, v, nullptr, mask_c, nullptr, nullptr, 0, kq_scale, il);
                cur = cur ? ggml_concat(ctx0, cur, cur_c, 1) : (n_q > c_dense ? ggml_dup(ctx0, cur_c) : cur_c);
                ggml_build_forward_expand(gf, cur);
            }
        } else {
        ggml_tensor * k_2d = ggml_view_2d(ctx0, k, k->ne[0] * k->ne[1], k->ne[2], k->nb[2], 0);
        ggml_tensor * v_2d = ggml_view_2d(ctx0, v, v->ne[0] * v->ne[1], v->ne[2], v->nb[2], 0);
        const int64_t c_attn = 32;
        if (n_q <= c_attn) {
            ggml_tensor * idx   = ggml_reshape_1d(ctx0, top_k, n_sel * n_q);
            ggml_tensor * k_sel = ggml_cast(ctx0, ggml_get_rows(ctx0, k_2d, idx), GGML_TYPE_F16);
            ggml_tensor * v_sel = ggml_cast(ctx0, ggml_get_rows(ctx0, v_2d, idx), GGML_TYPE_F16);
            k_sel = ggml_reshape_4d(ctx0, k_sel, k->ne[0], k->ne[1], n_sel, n_q);
            v_sel = ggml_reshape_4d(ctx0, v_sel, v->ne[0], v->ne[1], n_sel, n_q);
            cb(k_sel, "dsa_k_sel", il);
            cb(v_sel, "dsa_v_sel", il);

            ggml_tensor * mask_sel = nullptr;
            if (!mask && inp_idx && inp_idx->pos_mode) {
                mask_sel = ggml_qsa_select(ctx0, top_k, inp_idx->dummy_score, inp_idx->cell_pos, inp_idx->tok_pos, 1, GGML_QSA_SELECT_MASK);
                mask_sel = ggml_reshape_4d(ctx0, mask_sel, n_sel, 1, 1, n_q);
            } else {
                ggml_tensor * kq_rows = ggml_view_3d(ctx0, mask, 1, mask->ne[0], n_q, mask->nb[0], mask->nb[1], 0);
                mask_sel = ggml_get_rows(ctx0, kq_rows, top_k); // [1, n_sel, n_q]
                mask_sel = ggml_cast(ctx0, ggml_reshape_4d(ctx0, mask_sel, n_sel, 1, 1, n_q), GGML_TYPE_F16);
            }
            cb(mask_sel, "dsa_mask_sel", il);

            cur = build_attn_mha(q_cur, k_sel, v_sel, nullptr, mask_sel, nullptr, nullptr, 0, kq_scale, il);
        } else {
            for (int64_t c0 = 0; c0 < n_q; c0 += c_attn) {
                const int64_t nc = std::min<int64_t>(c_attn, n_q - c0);
                ggml_tensor * q_c   = ggml_view_3d(ctx0, q_cur, q_cur->ne[0], q_cur->ne[1], nc, q_cur->nb[1], q_cur->nb[2], c0 * q_cur->nb[2]);
                ggml_tensor * tk_c  = ggml_view_2d(ctx0, top_k, n_sel, nc, top_k->nb[1], c0 * top_k->nb[1]);
                ggml_tensor * idx_c = ggml_reshape_1d(ctx0, tk_c, n_sel * nc);
                ggml_tensor * k_sel = ggml_cast(ctx0, ggml_get_rows(ctx0, k_2d, idx_c), GGML_TYPE_F16);
                ggml_tensor * v_sel = ggml_cast(ctx0, ggml_get_rows(ctx0, v_2d, idx_c), GGML_TYPE_F16);
                k_sel = ggml_reshape_4d(ctx0, k_sel, k->ne[0], k->ne[1], n_sel, nc);
                v_sel = ggml_reshape_4d(ctx0, v_sel, v->ne[0], v->ne[1], n_sel, nc);

                ggml_tensor * mask_sel = nullptr;
                if (!mask && inp_idx && inp_idx->pos_mode) {
                    ggml_tensor * tp_c = ggml_view_1d(ctx0, inp_idx->tok_pos, nc, c0 * sizeof(int32_t));
                    ggml_tensor * sc_c = ggml_view_2d(ctx0, inp_idx->dummy_score, 1, nc, inp_idx->dummy_score->nb[1], c0 * inp_idx->dummy_score->nb[1]);
                    mask_sel = ggml_qsa_select(ctx0, tk_c, sc_c, inp_idx->cell_pos, tp_c, 1, GGML_QSA_SELECT_MASK);
                    mask_sel = ggml_reshape_4d(ctx0, mask_sel, n_sel, 1, 1, nc);
                } else {
                    ggml_tensor * kq_rows_c = ggml_view_3d(ctx0, mask, 1, mask->ne[0], nc, mask->nb[0], mask->nb[1], c0 * mask->nb[1]);
                    mask_sel = ggml_get_rows(ctx0, kq_rows_c, tk_c);
                    mask_sel = ggml_cast(ctx0, ggml_reshape_4d(ctx0, mask_sel, n_sel, 1, 1, nc), GGML_TYPE_F16);
                }

                ggml_tensor * cur_c = build_attn_mha(q_c, k_sel, v_sel, nullptr, mask_sel, nullptr, nullptr, 0, kq_scale, il);
                cur = cur ? ggml_concat(ctx0, cur, cur_c, 1) : cur_c;
                ggml_build_forward_expand(gf, cur);
            }
        }
        }
    } else {
        cur = build_attn_mha(q_cur, k, v, nullptr, mask, nullptr, nullptr, 0, kq_scale, il);
    }
    cb(cur, "kqv_out", il);

    if (inp->self_v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot);
    }
    return build_lora_mm(wo, cur);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    const auto & nc = static_cast<const llama_model_nemochonk &>(model);
    // Emit latent projection before router logits so logits -> topk -> up_exps are adjacent
    // and fuse into k_moe_hosted_enter (Wave32 router + topk + d_exp_addr lookup).
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    static const bool fuse_shexp_launch = getenv("GGML_CUDA_MOE_FUSE_SHEXP_LAUNCH") &&
            atoi(getenv("GGML_CUDA_MOE_FUSE_SHEXP_LAUNCH")) != 0;
    if (fuse_shexp_launch && n_tokens <= 8) {
        ggml_build_forward_expand(gf, latent);
        ggml_build_forward_expand(gf, logits);
    } else if (n_tokens <= 64) {
        // Emit latent_down before router so logits -> topk -> up_exps are strictly adjacent (zero intervening nodes)
        // for k_moe_hosted_enter BF16 router + sigmoid/bias topk deferral, while latent_down consumes shortcut's q8_1_out.
        ggml_build_forward_expand(gf, latent);
    }
    ggml_tensor * tp_map = nc.tp_exp_map();
    const bool tp_moe_cache = !tp_map && hparams.n_layer_nextn == 0 &&
            cparams.moe_cache_mode != LLAMA_MOE_CACHE_MODE_OFF &&
            llama_tp_expert_split_on() &&
            nc.tp_prefill_map(il) != nullptr;
    // Build shared expert before build_moe_ffn and interleave it between routed down_exps and its
    // weighted sum (only for hosted decode/MTP): overlaps shared expert with CPU misses on stream 0
    // AND enables GGML_CUDA_MOE_SHEXP_STREAM=5 lock-free stream-1 overlap with GPU u_down.
    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr, nullptr,
            nullptr,          nullptr, nullptr,
            l.ffn_down_shexp, nullptr, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    static const bool interleave_on = !getenv("LLAMA_NEMOCHONK_SHEXP_INTERLEAVE") ||
            atoi(getenv("LLAMA_NEMOCHONK_SHEXP_INTERLEAVE")) != 0;
    const bool use_interleave = interleave_on && !tp_map && n_tokens <= 64 &&
            cparams.moe_cache_mode != LLAMA_MOE_CACHE_MODE_OFF && !nc.hot_layer(il);
    // Direct-VRAM TP/EP uses tp_map for all batches.
    // moe-cache TP mode uses the clean 7-node hosted block for n_tokens <= 64 (decode / MTP / DFlash2),
    // and per-layer tp_prefill_map(il) for larger unpacked prefills so MMQ + prefill_residents split 50/50.
    moe_tp_map = tp_map ? tp_map : (tp_moe_cache && n_tokens > 64 ? nc.tp_prefill_map(il) : nullptr);
    moe_hot = (tp_map || tp_moe_cache) ? nullptr : nc.hot_layer(il);
    moe_interleave = use_interleave ? shared : nullptr;
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    moe_interleave = nullptr;
    moe_hot = nullptr;
    moe_tp_map = nullptr;
    // TP/EP (direct-VRAM or moe-cache): each rank summed its owned experts in 768-wide latent space;
    // reduce BEFORE nonlinear ffn_routed_norm.
    if (tp_map || tp_moe_cache) {
        latent = llama_tp_wrap(ctx0, latent, n_tokens);
    }
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    auto * lu = build_lora_mm(l.ffn_latent_up, latent);
    if (hparams.n_layer_nextn == 0 && llama_tp_nemochonk_shexp_split_on()) {
        shared = llama_tp_wrap(ctx0, shared, n_tokens);
    }
    return ggml_add(ctx0, lu, shared);
}

void llama_model_nemochonk::graph::build_moe_routed_begin(
        ggml_tensor * routed, int il, ggml_tensor ** out_down, ggml_tensor ** out_weights) {
    const auto & l = model.layers[il];
    const int64_t n_expert      = hparams.n_expert;
    const int64_t n_expert_used = hparams.n_expert_used(il);
    const int64_t d_latent      = hparams.moe_latent_size;

    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    static const bool fuse_shexp_launch = getenv("GGML_CUDA_MOE_FUSE_SHEXP_LAUNCH") &&
            atoi(getenv("GGML_CUDA_MOE_FUSE_SHEXP_LAUNCH")) != 0;
    if (fuse_shexp_launch && n_tokens <= 8) {
        ggml_build_forward_expand(gf, latent);
        ggml_build_forward_expand(gf, logits);
    } else if (n_tokens <= 64) {
        // Emit latent_down before router so logits -> topk -> up_exps are strictly adjacent (zero intervening nodes)
        // for k_moe_hosted_enter BF16 router + sigmoid/bias topk deferral, while latent_down consumes shortcut's q8_1_out.
        ggml_build_forward_expand(gf, latent);
    }
    auto * probs  = ggml_sigmoid(ctx0, logits);
    cb(probs, "ffn_moe_probs", il);

    auto * selection_probs = probs;
    if (l.ffn_exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, hparams.router_bias_on_logits ? logits : probs, l.ffn_exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    auto * selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used);
    cb(selected_experts->src[0], "ffn_moe_argsort", il);
    cb(selected_experts, "ffn_moe_topk", il);

    auto * weights = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens), selected_experts);
    cb(weights, "ffn_moe_weights", il);
    if (hparams.expert_weights_norm) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        auto * weights_sum = ggml_clamp(ctx0, ggml_sum_rows(ctx0, weights), 6.103515625e-5, INFINITY);
        weights = ggml_reshape_3d(ctx0, ggml_div(ctx0, weights, weights_sum), 1, n_expert_used, n_tokens);
    }
    if (hparams.expert_weights_scale != 0.0f && hparams.expert_weights_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, hparams.expert_weights_scale);
    }
    ggml_build_forward_expand(gf, weights);

    auto * cur = ggml_reshape_3d(ctx0, latent, d_latent, 1, n_tokens);
    auto * up  = build_lora_mm_id(l.ffn_up_exps, cur, selected_experts);
    cb(up, "ffn_moe_up", il);
    auto * act = up;
    if (hparams.relu_clamp > 0.0f) {
        act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, act, 1.0f / hparams.relu_clamp)), hparams.relu_clamp);
    }
    act = ggml_sqr(ctx0, ggml_relu(ctx0, act));
    cb(act, "ffn_moe_act", il);
    auto * down = build_lora_mm_id(l.ffn_down_exps, act, selected_experts);
    cb(down, "ffn_moe_down", il);
    ggml_build_forward_expand(gf, down);

    *out_down    = down;
    *out_weights = weights;
}

ggml_tensor * llama_model_nemochonk::graph::build_moe_routed_finish(
        ggml_tensor * x, ggml_tensor * down, ggml_tensor * weights, int il) {
    const auto & l = model.layers[il];
    const auto & nc = static_cast<const llama_model_nemochonk &>(model);
    const int64_t n_expert_used = hparams.n_expert_used(il);
    const int64_t d_latent      = hparams.moe_latent_size;

    // Run shared expert BEFORE reading `down` so shared expert also overlaps with CPU misses.
    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr, nullptr,
            nullptr,          nullptr, nullptr,
            l.ffn_down_shexp, nullptr, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    ggml_build_forward_expand(gf, shared);

    // First reader of `down`: triggers ggml_cuda_moe_hosted_flush (k_moe_hosted_merge).
    auto * experts = ggml_mul(ctx0, down, weights);
    cb(experts, "ffn_moe_weighted", il);
    ggml_build_forward_expand(gf, experts);

    ggml_tensor * exp_views[LLAMA_MAX_EXPERTS] = { nullptr };
    for (int64_t i = 0; i < n_expert_used; ++i) {
        exp_views[i] = ggml_view_2d(ctx0, experts, d_latent, n_tokens, experts->nb[2], i * experts->nb[1]);
        ggml_build_forward_expand(gf, exp_views[i]);
    }
    ggml_tensor * latent = exp_views[0];
    for (int64_t i = 1; i < n_expert_used; ++i) {
        latent = ggml_add(ctx0, latent, exp_views[i]);
        ggml_build_forward_expand(gf, latent);
    }
    cb(latent, "ffn_moe_out", il);

    const bool tp_moe_cache = hparams.n_layer_nextn == 0 &&
            cparams.moe_cache_mode != LLAMA_MOE_CACHE_MODE_OFF &&
            llama_tp_expert_split_on() &&
            nc.tp_prefill_map(il) != nullptr;
    if (tp_moe_cache) {
        latent = llama_tp_wrap(ctx0, latent, n_tokens);
    }
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    auto * lu = build_lora_mm(l.ffn_latent_up, latent);
    if (hparams.n_layer_nextn == 0 && llama_tp_nemochonk_shexp_split_on()) {
        shared = llama_tp_wrap(ctx0, shared, n_tokens);
    }
    return ggml_add(ctx0, lu, shared);
}

// WP 4.3 (LLAMA_NEMOCHONK_PREFILL_HOIST=1): emit pre-mixer latent projection + router + topk
// ahead of GDP/MQA so async D2H of routing ids overlaps with the entire mixer and shared expert.
void llama_model_nemochonk::graph::build_moe_prefill_hoist_begin(
        ggml_tensor * routed, int il, ggml_tensor ** out_latent, ggml_tensor ** out_ids, ggml_tensor ** out_weights) {
    const auto & l = model.layers[il];
    const int64_t n_expert      = hparams.n_expert;
    const int64_t n_expert_used = hparams.n_expert_used(il);

    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * probs  = ggml_sigmoid(ctx0, logits);
    cb(probs, "ffn_moe_probs", il);

    auto * selection_probs = probs;
    if (l.ffn_exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, hparams.router_bias_on_logits ? logits : probs, l.ffn_exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    auto * selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used);
    cb(selected_experts->src[0], "ffn_moe_argsort", il);
    cb(selected_experts, "ffn_moe_topk", il);

    auto * weights = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens), selected_experts);
    cb(weights, "ffn_moe_weights", il);
    if (hparams.expert_weights_norm) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        auto * weights_sum = ggml_clamp(ctx0, ggml_sum_rows(ctx0, weights), 6.103515625e-5, INFINITY);
        weights = ggml_reshape_3d(ctx0, ggml_div(ctx0, weights, weights_sum), 1, n_expert_used, n_tokens);
    }
    if (hparams.expert_weights_scale != 0.0f && hparams.expert_weights_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, hparams.expert_weights_scale);
    }
    ggml_build_forward_expand(gf, latent);
    ggml_build_forward_expand(gf, selected_experts);
    ggml_build_forward_expand(gf, weights);

    *out_latent  = latent;
    *out_ids     = selected_experts;
    *out_weights = weights;
}

ggml_tensor * llama_model_nemochonk::graph::build_moe_prefill_hoist_finish(
        ggml_tensor * x, ggml_tensor * latent_in, ggml_tensor * selected_experts, ggml_tensor * weights, int il) {
    const auto & l = model.layers[il];
    const auto & nc = static_cast<const llama_model_nemochonk &>(model);
    const int64_t n_expert_used = hparams.n_expert_used(il);
    const int64_t d_latent      = hparams.moe_latent_size;

    // Emit shared expert before routed up/down so routing D2H finishes even earlier!
    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr, nullptr,
            nullptr,          nullptr, nullptr,
            l.ffn_down_shexp, nullptr, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    if (hparams.n_layer_nextn == 0 && llama_tp_nemochonk_shexp_split_on()) {
        shared = llama_tp_wrap(ctx0, shared, n_tokens);
    }
    ggml_build_forward_expand(gf, shared);

    auto * cur = ggml_reshape_3d(ctx0, latent_in, d_latent, 1, n_tokens);
    auto * up  = build_lora_mm_id(l.ffn_up_exps, cur, selected_experts);
    cb(up, "ffn_moe_up", il);
    auto * act = up;
    if (hparams.relu_clamp > 0.0f) {
        act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, act, 1.0f / hparams.relu_clamp)), hparams.relu_clamp);
    }
    act = ggml_sqr(ctx0, ggml_relu(ctx0, act));
    cb(act, "ffn_moe_act", il);
    auto * down = build_lora_mm_id(l.ffn_down_exps, act, selected_experts);
    cb(down, "ffn_moe_down", il);
    ggml_build_forward_expand(gf, down);

    auto * experts = ggml_mul(ctx0, down, weights);
    cb(experts, "ffn_moe_weighted", il);
    ggml_build_forward_expand(gf, experts);

    ggml_tensor * exp_views[LLAMA_MAX_EXPERTS] = { nullptr };
    for (int64_t i = 0; i < n_expert_used; ++i) {
        exp_views[i] = ggml_view_2d(ctx0, experts, d_latent, n_tokens, experts->nb[2], i * experts->nb[1]);
        ggml_build_forward_expand(gf, exp_views[i]);
    }
    ggml_tensor * latent = exp_views[0];
    for (int64_t i = 1; i < n_expert_used; ++i) {
        latent = ggml_add(ctx0, latent, exp_views[i]);
        ggml_build_forward_expand(gf, latent);
    }
    cb(latent, "ffn_moe_out", il);

    const bool tp_moe_cache = hparams.n_layer_nextn == 0 &&
            cparams.moe_cache_mode != LLAMA_MOE_CACHE_MODE_OFF &&
            llama_tp_expert_split_on() &&
            nc.tp_prefill_map(il) != nullptr;
    if (tp_moe_cache) {
        latent = llama_tp_wrap(ctx0, latent, n_tokens);
    }
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

// gated delta net with 3 householder updates per token
ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    // Emit wq, wk, wv, wg consecutively on the same input x so ggml-cuda's mmvq_multi / q8_planar_multi fuses all 4
    auto * q_proj = build_lora_mm(l.wq, x);
    auto * k_proj = build_lora_mm(l.wk, x);
    auto * v_proj = build_lora_mm(l.wv, x);
    auto * g_proj = build_lora_mm(l.wg, x);
    ggml_build_forward_expand(gf, q_proj);
    ggml_build_forward_expand(gf, k_proj);
    ggml_build_forward_expand(gf, v_proj);
    ggml_build_forward_expand(gf, g_proj);

    // Emit ssm_beta and ssm_alpha + gate ops immediately after q/k/v/g while x is still hot in L2 cache,
    // making conv -> qk_norm -> GATED_DELTA_NET -> silu(g)*out -> rms_norm -> mul(ssm_norm) 100% contiguous
    // for single-kernel fused decode GDP (GGML_CUDA_GDP_FUSED_DECODE=1).
    auto * beta_proj  = build_lora_mm(l.ssm_beta, x);
    auto * alpha_proj = build_lora_mm(l.ssm_alpha, x);
    ggml_build_forward_expand(gf, beta_proj);
    ggml_build_forward_expand(gf, alpha_proj);
    auto * beta = ggml_sigmoid(ctx0, beta_proj);
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, alpha_proj, l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }
    ggml_build_forward_expand(gf, beta);
    ggml_build_forward_expand(gf, g);

    auto * qkv = ggml_concat(ctx0, q_proj, k_proj, 0);
    qkv = ggml_concat(ctx0, qkv, v_proj, 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));
    // Queue right after build_conv_state's rollback copies so ggml-cuda fuses concat+copies+conv+silu into ssm_conv_cached
    ggml_build_forward_expand(gf, mixed);

    // q [d, h] and k [d, h*r] are contiguous at the start of mixed: one unified L2 norm fuses straight into ssm_conv_cached
    auto * qk_conv = ggml_view_4d(ctx0, mixed, d, (1 + r) * h, t, s,
            d * mixed->nb[0], mixed->nb[1], mixed->nb[2], 0);
    auto * qk_norm = build_gdn_l2_norm(ctx0, qk_conv, 1e-6f);
    ggml_build_forward_expand(gf, qk_norm);

    // Direct rectangular 128x64 views with native r=3 Householder steps (zero pad, zero cont!)
    auto * q_view = ggml_view_4d(ctx0, qk_norm, d, h, t, s,
            d * qk_norm->nb[0], qk_norm->nb[2], qk_norm->nb[3], 0);
    auto * k_view = ggml_view_4d(ctx0, qk_norm, d, h * r, t, s,
            d * qk_norm->nb[0], qk_norm->nb[2], qk_norm->nb[3], h * d * qk_norm->nb[0]);
    auto * v_view = ggml_view_4d(ctx0, mixed, v, h * r, t, s,
            v * mixed->nb[0], mixed->nb[1], mixed->nb[2], h * d * (1 + r) * mixed->nb[0]);

    auto * states = inp->mctx->get_s_l(il);
    // WP 2.3 (LLAMA_NEMOCHONK_GDP_REPLAY=1): with deferred commit (gdn_ctl), S has no rollback planes;
    // its rows are the cells themselves (indexed by s_copy_s_main / s_copy_s_extra, mirroring qwen4exp).
    auto * state_raw = inp->gdn_ctl
        ? build_rs(states, inp->s_copy_s_main, inp->s_copy_s_extra, hparams.n_embd_s(), s,
                   inp->mctx->get_n_rs(), inp->mctx->get_head(), inp->mctx->get_size(), inp->mctx->get_rs_z())
        : build_rs(inp, states, hparams.n_embd_s(), s);
    auto * state = ggml_reshape_4d(ctx0, state_raw, d, v, h, s);
    auto * out = build_recurrent_attn(inp, states,
            q_view,
            k_view,
            v_view,
            ggml_reshape_4d(ctx0, g,    1, h,     t, s),
            ggml_reshape_4d(ctx0, beta, 1, h * r, t, s), state, il, 1);
    out = ggml_reshape_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, g_proj));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}

// ---------------------------------------------------------------------------------------------------------------------
// Hot experts (LLAMA_NEMOCHONK_HOT=1, with the experts in host memory: --cpu-moe). The expert cache of this build hosts
// gated experts only, so for NemoChonk's ungated ones this keeps, per layer, the most used experts resident on the GPU.
// Decode (a few tokens) then computes the resident experts on the GPU and only the others on the CPU (see
// llm_moe_hot in llama-graph.h): with ~85-90% of the routed experts resident, the CPU's share of a token falls to
// a tenth, and a draft's verification (up to 8 tokens) stops reading ten times the experts of one.
//   LLAMA_NEMOCHONK_HOT=1                  on
//   LLAMA_NEMOCHONK_HOT_PROFILE=FILE       the routing profile that picks the experts (see below); none: the first n
//   LLAMA_NEMOCHONK_HOT_PROFILE_OUT=FILE   collect: count the selected experts of every layer into FILE (no hot experts)
//   LLAMA_NEMOCHONK_HOT_EXPERTS=N          experts per layer instead of what the free memory of each device allows
//   LLAMA_NEMOCHONK_HOT_MARGIN_MB=N        memory left free on each device (default: 1.25 GiB, or 1/16 of the device)
// The memory is measured once the first context has reserved its compute buffers (llama_context::sched_reserve)
// ---------------------------------------------------------------------------------------------------------------------

struct llama_model_nemochonk::hot_state {
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
    std::vector<llm_moe_hot>             layers;   // [n_layer_all]
    // zero-copy cold experts: the host ranges registered with the GPU runtime, unregistered with the model
    std::vector<void *>                  zc_ranges;
    void                              (* zc_unregister)(void *) = nullptr;

    ~hot_state() {
        if (zc_unregister) {
            for (void * p : zc_ranges) {
                zc_unregister(p);
            }
        }
    }
};

const llm_moe_hot * llama_model_nemochonk::hot_layer(int il) const {
    if (!hot || il < 0 || (size_t) il >= hot->layers.size()) {
        return nullptr;
    }
    const llm_moe_hot * l = &hot->layers[il];
    return l->up || l->prof_fn ? l : nullptr;
}

namespace {

struct nchot_profile {
    std::mutex            mu;
    std::vector<uint32_t> counts;   // [n_layer][n_expert]
    uint32_t              n_layer  = 0;
    uint32_t              n_expert = 0;
    std::string           path;
    uint64_t              calls    = 0;
    int                   first_il = -1;
};

nchot_profile & nchot_prof() {
    static nchot_profile p;
    return p;
}

const uint32_t NCHOT_MAGIC = 0x5048434eu;   // "NCHP"

bool nchot_read_profile(const std::string & path, uint32_t n_layer, uint32_t n_expert, std::vector<uint32_t> & counts) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    uint32_t hdr[3] = {0, 0, 0};
    f.read((char *) hdr, sizeof(hdr));
    if (!f || hdr[0] != NCHOT_MAGIC || hdr[1] != n_layer || hdr[2] != n_expert) {
        return false;
    }
    counts.assign((size_t) n_layer*n_expert, 0);
    f.read((char *) counts.data(), counts.size()*sizeof(uint32_t));
    return (bool) f;
}

void nchot_write_profile(nchot_profile & p) {
    const std::string tmp = p.path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        const uint32_t hdr[3] = {NCHOT_MAGIC, p.n_layer, p.n_expert};
        f.write((const char *) hdr, sizeof(hdr));
        f.write((const char *) p.counts.data(), p.counts.size()*sizeof(uint32_t));
    }
    std::rename(tmp.c_str(), p.path.c_str());
}

// ggml_map_custom1 on a layer's selected experts [n_used, n_tokens] (I32): counts them
void nchot_prof_fn(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * ud) {
    (void) dst; (void) nth;
    if (ith != 0) {
        return;
    }
    auto & p = nchot_prof();
    const int il = (int) (intptr_t) ud;
    std::lock_guard<std::mutex> lock(p.mu);
    if ((size_t) il >= p.n_layer) {
        return;
    }
    for (int64_t t = 0; t < a->ne[1]; ++t) {
        for (int64_t k = 0; k < a->ne[0]; ++k) {
            const int32_t e = *(const int32_t *) ((const char *) a->data + t*a->nb[1] + k*a->nb[0]);
            if (e >= 0 && (uint32_t) e < p.n_expert) {
                p.counts[(size_t) il*p.n_expert + e]++;
            }
        }
    }
    // the first MoE layer's calls count the graph evaluations (layer 0 is a dense block); a small file, so often
    if (il == p.first_il && (++p.calls % 16) == 0) {
        nchot_write_profile(p);
    }
}

} // namespace

// called by llama_context::sched_reserve once its buffers exist; builds the hot experts once for the model
bool llama_nemochonk_hot_build(const llama_model & model_);
bool llama_nemochonk_hot_build(const llama_model & model_) {
    if (model_.arch != LLM_ARCH_NEMOCHONK) {
        return false;
    }
    auto & model = const_cast<llama_model_nemochonk &>(static_cast<const llama_model_nemochonk &>(model_));
    const auto & hp = model.hparams;
    if (model.hot || hp.no_alloc || hp.n_layer_nextn > 0) {
        return false;
    }
    const char * prof_out = getenv("LLAMA_NEMOCHONK_HOT_PROFILE_OUT");
    const bool on = getenv("LLAMA_NEMOCHONK_HOT") && atoi(getenv("LLAMA_NEMOCHONK_HOT")) != 0;
    if (!on && !(prof_out && *prof_out)) {
        return false;
    }
    model.hot = std::make_shared<llama_model_nemochonk::hot_state>();
    auto & hs = *model.hot;
    const uint32_t n_layer  = hp.n_layer();
    const uint32_t n_expert = hp.n_expert;
    hs.layers.assign(hp.n_layer_all, llm_moe_hot());

    if (prof_out && *prof_out) {
        // collect mode: the host-resident layers' routing is counted, nothing is made resident
        auto & p = nchot_prof();
        std::lock_guard<std::mutex> lock(p.mu);
        p.n_layer = n_layer;
        p.n_expert = n_expert;
        p.path = prof_out;
        p.counts.assign((size_t) n_layer*n_expert, 0);
        std::vector<uint32_t> old;
        if (nchot_read_profile(p.path, n_layer, n_expert, old)) {
            p.counts = old;   // keep adding to an earlier run's counts
        }
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (model.layers[il].ffn_up_exps) {
                hs.layers[il].prof_fn = nchot_prof_fn;
                hs.layers[il].prof_ud = (void *) (intptr_t) il;
                if (p.first_il < 0) {
                    p.first_il = (int) il;
                }
            }
        }
        fprintf(stderr, "nemochonk hot experts: collecting the routing profile into %s\n", prof_out);
        return true;
    }

    // the layers whose experts are in host memory, by the device that runs the layer
    std::map<ggml_backend_dev_t, std::vector<uint32_t>> by_dev;
    for (uint32_t il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        if (!l.ffn_up_exps || !l.ffn_down_exps || !l.ffn_up_exps->buffer || !ggml_backend_buffer_is_host(l.ffn_up_exps->buffer) ||
                l.ffn_up_exps->nb[2] != l.ffn_up_exps->nb[1]*l.ffn_up_exps->ne[1] ||
                l.ffn_down_exps->nb[2] != l.ffn_down_exps->nb[1]*l.ffn_down_exps->ne[1]) {
            continue;
        }
        ggml_backend_dev_t dev = model.dev_layer((int) il);
        // LLAMA_NEMOCHONK_HOT_ALLOW_CPU=1 (a test of the graph on a CPU-only machine): the "resident" copies in host memory
        static const bool allow_cpu = getenv("LLAMA_NEMOCHONK_HOT_ALLOW_CPU") && atoi(getenv("LLAMA_NEMOCHONK_HOT_ALLOW_CPU")) != 0;
        if (!dev || (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && !allow_cpu)) {
            continue;
        }
        by_dev[dev].push_back(il);
    }
    if (by_dev.empty()) {
        fprintf(stderr, "nemochonk hot experts: no layer has its experts in host memory on a GPU layer (use --cpu-moe)\n");
        return false;
    }

    std::vector<uint32_t> counts;
    const char * prof_in = getenv("LLAMA_NEMOCHONK_HOT_PROFILE");
    const bool have_prof = prof_in && *prof_in && nchot_read_profile(prof_in, n_layer, n_expert, counts);
    if (prof_in && *prof_in && !have_prof) {
        fprintf(stderr, "nemochonk hot experts: profile %s unreadable or for another model, using the first experts of each layer\n", prof_in);
    } else if (!have_prof) {
        fprintf(stderr, "nemochonk hot experts: no routing profile (LLAMA_NEMOCHONK_HOT_PROFILE), using the first experts of each layer\n");
    }
    const int64_t force_h = getenv("LLAMA_NEMOCHONK_HOT_EXPERTS") ? atoll(getenv("LLAMA_NEMOCHONK_HOT_EXPERTS")) : 0;
    const char * margin_env = getenv("LLAMA_NEMOCHONK_HOT_MARGIN_MB");
    const char * rsv_env    = getenv("LLAMA_NEMOCHONK_HOT_RESERVE_MB");

    double covered = 0.0, total_w = 0.0;
    size_t total_bytes = 0;
    for (auto & [dev, layers] : by_dev) {
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(dev, &free_b, &total_b);
        // + what a draft model loaded after this will take (common/arg.cpp), shared by the devices that hot experts are on
        const size_t reserve = rsv_env ? ((size_t) atoll(rsv_env) << 20)/by_dev.size() : 0;
        const size_t margin  = (margin_env ? (size_t) atoll(margin_env) << 20 : std::max<size_t>((size_t) 1280 << 20, total_b/16)) + reserve;
        const size_t budget = free_b > margin ? free_b - margin : 0;
        size_t per_expert = 0;   // the dearest layer's: one count for all of the device's layers
        for (uint32_t il : layers) {
            const auto & l = model.layers[il];
            per_expert = std::max(per_expert, (size_t) (l.ffn_up_exps->nb[2] + l.ffn_down_exps->nb[2]));
        }
        int64_t h = (int64_t) std::min<size_t>(n_expert, budget/(layers.size()*per_expert));
        if (force_h > 0) {
            h = std::min<int64_t>(force_h, n_expert);
        }
        fprintf(stderr, "nemochonk hot experts: %s: %zu layers, %.0f MiB free of %.0f, margin %.0f MiB -> %d of %u experts per layer\n",
                ggml_backend_dev_name(dev), layers.size(), free_b/1048576.0, total_b/1048576.0, margin/1048576.0, (int) h, n_expert);
        if (h < 1) {
            continue;
        }

        ggml_init_params ip = { ggml_tensor_overhead()*(3*layers.size() + 8), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        if (!ctx) {
            continue;
        }
        hs.ctxs.emplace_back(ctx);
        for (uint32_t il : layers) {
            const auto & l = model.layers[il];
            llm_moe_hot & hl = hs.layers[il];
            hl.up   = ggml_new_tensor_3d(ctx, l.ffn_up_exps->type,   l.ffn_up_exps->ne[0],   l.ffn_up_exps->ne[1],   h);
            hl.down = ggml_new_tensor_3d(ctx, l.ffn_down_exps->type, l.ffn_down_exps->ne[0], l.ffn_down_exps->ne[1], h);
            hl.map  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert);
            ggml_format_name(hl.up,   "hot_up.%u",   il);
            ggml_format_name(hl.down, "hot_down.%u", il);
            ggml_format_name(hl.map,  "hot_map.%u",  il);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(dev));
        if (!buf) {
            fprintf(stderr, "nemochonk hot experts: %s: the allocation failed, no hot experts there\n", ggml_backend_dev_name(dev));
            for (uint32_t il : layers) {
                hs.layers[il] = llm_moe_hot();
            }
            continue;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        hs.bufs.emplace_back(buf);
        total_bytes += ggml_backend_buffer_get_size(buf);

        std::vector<uint8_t> tmp;
        for (uint32_t il : layers) {
            const auto & l = model.layers[il];
            llm_moe_hot & hl = hs.layers[il];
            std::vector<uint32_t> order(n_expert);
            std::iota(order.begin(), order.end(), 0u);
            if (have_prof) {
                const uint32_t * c = counts.data() + (size_t) il*n_expert;
                std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return c[a] > c[b]; });
                for (uint32_t e = 0; e < n_expert; ++e) {
                    total_w += c[e];
                }
                for (int64_t k = 0; k < h; ++k) {
                    covered += c[order[k]];
                }
            }
            order.resize(h);
            std::sort(order.begin(), order.end());
            std::vector<float> map(n_expert, -1.0f);
            for (int64_t k = 0; k < h; ++k) {
                map[order[k]] = (float) k;
                const size_t su = (size_t) l.ffn_up_exps->nb[2], sd = (size_t) l.ffn_down_exps->nb[2];
                ggml_backend_tensor_set(hl.up,   (const char *) l.ffn_up_exps->data   + (size_t) order[k]*su, (size_t) k*su, su);
                ggml_backend_tensor_set(hl.down, (const char *) l.ffn_down_exps->data + (size_t) order[k]*sd, (size_t) k*sd, sd);
            }
            ggml_backend_tensor_set(hl.map, map.data(), 0, map.size()*sizeof(float));
        }
    }
    if (have_prof && total_w > 0) {
        fprintf(stderr, "nemochonk hot experts: %.0f MiB resident, %.1f%% of the profiled routing hits them\n", total_bytes/1048576.0, 100.0*covered/total_w);
    } else {
        fprintf(stderr, "nemochonk hot experts: %.0f MiB resident\n", total_bytes/1048576.0);
    }

    // Zero-copy cold experts (LLAMA_NEMOCHONK_ZC=1): the host-resident experts of the layers that have hot copies are registered
    // with the GPU runtime and read in place by the GPU (a buffer of the device's type over the mapped weights), so the product
    // of the experts that are not resident runs on the GPU too, in the same graph: no CPU hop for the ids, the CPU's products and
    // the copies of their results back. The reads cross the PCIe link (about 0.25 ms for an expert at 14 GB/s)
    if (getenv("LLAMA_NEMOCHONK_ZC") && atoi(getenv("LLAMA_NEMOCHONK_ZC")) != 0) {
        typedef bool                  (* reg_fn_t)(void *, size_t);
        typedef void                  (* unreg_fn_t)(void *);
        typedef ggml_backend_buffer_t (* from_fn_t)(ggml_backend_buffer_type_t, void *, size_t);
        const int64_t t0 = ggml_time_ms();
        const uintptr_t page = 4096;
        struct zc_item { uint32_t il; ggml_backend_dev_t dev; uintptr_t beg, end; int range; };
        std::vector<zc_item> items;
        std::map<ggml_backend_dev_t, std::tuple<reg_fn_t, unreg_fn_t, from_fn_t>> fns;
        for (auto & [dev, layers] : by_dev) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            reg_fn_t   rf = (reg_fn_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_range");
            unreg_fn_t uf = (unreg_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_range");
            from_fn_t  ff = (from_fn_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_buffer_from_host_range");
            if (!rf || !uf || !ff) {
                fprintf(stderr, "nemochonk hot experts: %s cannot read host memory in place (backend without the zero-copy calls)\n", ggml_backend_dev_name(dev));
                continue;
            }
            fns[dev] = { rf, uf, ff };
            for (uint32_t il : layers) {
                if (!hs.layers[il].up) {
                    continue;
                }
                const auto & l = model.layers[il];
                for (const ggml_tensor * t : { l.ffn_up_exps, l.ffn_down_exps }) {
                    const uintptr_t b = (uintptr_t) t->data, e = b + ggml_nbytes(t);
                    items.push_back({ il, dev, b & ~(page - 1), (e + page - 1) & ~(page - 1), -1 });
                }
            }
        }
        // the page-aligned ranges merged where they touch, registered in pieces of at most 4 GiB
        std::vector<size_t> order(items.size());
        std::iota(order.begin(), order.end(), (size_t) 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return items[a].beg < items[b].beg; });
        struct zc_range { uintptr_t beg, end; bool ok; };
        std::vector<zc_range> ranges;
        for (size_t k : order) {
            if (!ranges.empty() && items[k].beg <= ranges.back().end) {
                ranges.back().end = std::max(ranges.back().end, items[k].end);
            } else {
                ranges.push_back({ items[k].beg, items[k].end, true });
            }
            items[k].range = (int) ranges.size() - 1;
        }
        const size_t piece_max = (size_t) 4 << 30;
        double reg_gib = 0.0;
        for (auto & r : ranges) {
            std::vector<void *> done;
            reg_fn_t rf = std::get<0>(fns.begin()->second);
            for (uintptr_t p = r.beg; p < r.end && r.ok; p += piece_max) {
                const size_t n = std::min<size_t>(piece_max, r.end - p);
                if (rf((void *) p, n)) {
                    done.push_back((void *) p);
                } else {
                    r.ok = false;
                }
            }
            if (r.ok) {
                reg_gib += (r.end - r.beg)/1073741824.0;
                hs.zc_ranges.insert(hs.zc_ranges.end(), done.begin(), done.end());
                hs.zc_unregister = std::get<1>(fns.begin()->second);
            } else {
                for (void * p : done) {
                    std::get<1>(fns.begin()->second)(p);
                }
            }
        }
        // per device: one buffer over the span of its tensors, the layers' full expert tensors placed in it by hand
        const int64_t zc_tokens = getenv("LLAMA_NEMOCHONK_ZC_MAX_TOKENS") ? atoll(getenv("LLAMA_NEMOCHONK_ZC_MAX_TOKENS")) : 4;
        size_t n_zc = 0;
        for (auto & [dev, fn] : fns) {
            uintptr_t lo = UINTPTR_MAX, hi = 0;
            std::vector<uint32_t> ok_layers;
            for (uint32_t il : by_dev.at(dev)) {
                bool ok = hs.layers[il].up != nullptr;
                uintptr_t blo = UINTPTR_MAX, bhi = 0;
                for (const zc_item & it : items) {
                    if (it.il == il && it.dev == dev) {
                        ok = ok && it.range >= 0 && ranges[it.range].ok;
                        blo = std::min(blo, it.beg);
                        bhi = std::max(bhi, it.end);
                    }
                }
                const auto & l = model.layers[il];
                ok = ok && l.ffn_up_exps->nb[1] == ggml_row_size(l.ffn_up_exps->type, l.ffn_up_exps->ne[0]) &&
                           l.ffn_down_exps->nb[1] == ggml_row_size(l.ffn_down_exps->type, l.ffn_down_exps->ne[0]);
                if (ok) {
                    ok_layers.push_back(il);
                    lo = std::min(lo, blo);
                    hi = std::max(hi, bhi);
                }
            }
            if (ok_layers.empty()) {
                continue;
            }
            ggml_backend_buffer_t buf = std::get<2>(fn)(ggml_backend_dev_buffer_type(dev), (void *) lo, hi - lo);
            if (!buf) {
                continue;
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            hs.bufs.emplace_back(buf);
            ggml_init_params ip = { ggml_tensor_overhead()*(2*ok_layers.size() + 4), nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            if (!ctx) {
                continue;
            }
            hs.ctxs.emplace_back(ctx);
            for (uint32_t il : ok_layers) {
                const auto & l = model.layers[il];
                llm_moe_hot & hl = hs.layers[il];
                hl.up_zc   = ggml_new_tensor_3d(ctx, l.ffn_up_exps->type,   l.ffn_up_exps->ne[0],   l.ffn_up_exps->ne[1],   l.ffn_up_exps->ne[2]);
                hl.down_zc = ggml_new_tensor_3d(ctx, l.ffn_down_exps->type, l.ffn_down_exps->ne[0], l.ffn_down_exps->ne[1], l.ffn_down_exps->ne[2]);
                ggml_format_name(hl.up_zc,   "zc_up.%u",   il);
                ggml_format_name(hl.down_zc, "zc_down.%u", il);
                hl.up_zc->buffer   = buf;
                hl.up_zc->data     = l.ffn_up_exps->data;
                hl.down_zc->buffer = buf;
                hl.down_zc->data   = l.ffn_down_exps->data;
                hl.zc_max_tokens   = zc_tokens;
                n_zc++;
            }
        }
        fprintf(stderr, "nemochonk hot experts: zero-copy cold experts: %zu layers, %.1f GiB of host memory registered in %.1f s%s\n",
                n_zc, reg_gib, (ggml_time_ms() - t0)/1000.0, n_zc ? "" : " (none: the cold experts stay on the CPU)");
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Direct-VRAM expert-parallel TP (LLAMA_TP=1): when each rank's expert slice fits in free GPU VRAM (e.g. IQ3_XXS on
// 2x RX 7900 XT: 16.08 GiB/GPU), upload [e_beg, e_beg + e_cnt) directly into a single GPU buffer after dense VRAM
// compaction. Zero moe-cache dispatch tax, zero PCIe misses, full GPU decode (mmvq) + full GPU prefill (mmq).
//   LLAMA_TP_EXPERT_VRAM=1             enable direct VRAM expert upload (default 0: leave experts in host RAM for moe-cache)
//   LLAMA_TP_EXPERT_VRAM_MARGIN_MB=N   minimum free VRAM to keep per GPU for KV + indexer + compute (default 1280)
//   GGML_TP_EXPERT_PCT0=N              percentage of experts assigned to rank 0 (default 50; e.g. 46-48 with MTP on GPU 0)
// ---------------------------------------------------------------------------------------------------------------------

struct llama_model_nemochonk::tp_exp_state {
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    ggml_tensor *           map   = nullptr;
    std::vector<ggml_tensor *> prefill_maps; // [n_layer]: per-layer identity/-1 map for moe-cache unpacked TP prefill
    int64_t                 e_beg = 0;
    int64_t                 e_cnt = 0;
};

ggml_tensor * llama_model_nemochonk::tp_exp_map() const {
    return tp_exp ? tp_exp->map : nullptr;
}

ggml_tensor * llama_model_nemochonk::tp_prefill_map(int il) const {
    if (!tp_exp || il < 0 || il >= (int) tp_exp->prefill_maps.size()) {
        return nullptr;
    }
    return tp_exp->prefill_maps[il];
}

// Allocate tiny (~64 KB) per-layer GPU ownership maps for moe-cache TP mode (when experts stay on host).
// Entry e is (float)e if this rank owns (il, e) under moe-cache's TP partition, else -1.0f.
static void llama_nemochonk_tp_init_prefill_maps(llama_model_nemochonk & model, int rank, int nranks) {
    if (!llama_tp_expert_split_on()) {
        return;
    }
    const auto & hp = model.hparams;
    if (hp.no_alloc || hp.n_layer_nextn > 0 || hp.n_expert == 0 || model.devices.empty() || nranks != 2) {
        return;
    }
    ggml_backend_dev_t dev = model.devices[0].dev;
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(buft), 256);
    const int64_t n_expert = hp.n_expert;
    std::vector<uint32_t> moe_layers;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        const auto & l = model.layers[il];
        if (l.ffn_up_exps && l.ffn_down_exps && l.ffn_up_exps->ne[2] == n_expert) {
            moe_layers.push_back(il);
        }
    }
    if (moe_layers.empty()) {
        return;
    }
    const size_t map_bytes = (n_expert * sizeof(float) + align - 1) & ~(align - 1);
    const size_t total_bytes = map_bytes * moe_layers.size();
    ggml_backend_buffer_t gpu_buf = ggml_backend_buft_alloc_buffer(buft, total_bytes);
    if (!gpu_buf) {
        return;
    }
    ggml_backend_buffer_set_usage(gpu_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_init_params ip = { ggml_tensor_overhead() * (moe_layers.size() + 4), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        ggml_backend_buffer_free(gpu_buf);
        return;
    }
    auto st = std::make_shared<llama_model_nemochonk::tp_exp_state>();
    st->ctx.reset(ctx);
    st->buf.reset(gpu_buf);
    st->prefill_maps.assign(hp.n_layer(), nullptr);

    uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(gpu_buf);
    size_t off = 0;
    std::vector<float> hmap((size_t) n_expert);
    for (uint32_t il : moe_layers) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert);
        ggml_format_name(t, "tp_prefill_map.%u", il);
        t->buffer = gpu_buf;
        t->data   = base + off;
        ggml_backend_buffer_init_tensor(gpu_buf, t);
        for (int64_t e = 0; e < n_expert; ++e) {
            const bool owns = ggml_moe_cache.tp_owns_expert
                ? ggml_moe_cache.tp_owns_expert((int) il, (int) e, rank)
                : (((il + (uint32_t) e) & 1u) == (uint32_t) rank);
            hmap[(size_t) e] = owns ? (float) e : -1.0f;
        }
        ggml_backend_tensor_set(t, hmap.data(), 0, hmap.size() * sizeof(float));
        st->prefill_maps[il] = t;
        off += map_bytes;
    }
    model.tp_exp = std::move(st);
    fprintf(stderr, "nemochonk tp-cache: rank %d (%s): initialized %zu per-layer TP prefill maps (%.1f KiB VRAM; experts hosted by moe-cache)\n",
            rank, ggml_backend_dev_name(dev), moe_layers.size(), total_bytes / 1024.0);
}

static std::atomic<int> g_nemochonk_tp_exp_r0{-1}; // -1 unset, 0 host, 1 vram

bool llama_nemochonk_tp_upload_experts(llama_model_base & model_, int rank, int nranks) {
    if (model_.arch != LLM_ARCH_NEMOCHONK || nranks != 2 || rank < 0 || rank >= nranks) {
        return false;
    }
    auto & model = static_cast<llama_model_nemochonk &>(model_);
    const char * ev = getenv("LLAMA_TP_EXPERT_VRAM");
    // Default off (moe-cache hosts experts cleanly across 20-24 GB cards); set LLAMA_TP_EXPERT_VRAM=1 to opt in.
    if (!ev || atoi(ev) == 0) {
        if (rank == 0) g_nemochonk_tp_exp_r0.store(0);
        llama_nemochonk_tp_init_prefill_maps(model, rank, nranks);
        return false;
    }
    if (rank == 1 && g_nemochonk_tp_exp_r0.load() == 0) {
        llama_nemochonk_tp_init_prefill_maps(model, rank, nranks);
        return false; // stay symmetric with rank 0 (both ranks keep experts on host)
    }
    const auto & hp = model.hparams;
    if (hp.no_alloc || hp.n_layer_nextn > 0 || hp.n_expert == 0 || model.devices.empty()) {
        return false;
    }

    ggml_backend_dev_t dev = model.devices[0].dev;
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(buft), 256);

    int pct0 = 50;
    if (const char * p = getenv("GGML_TP_EXPERT_PCT0")) {
        int v = atoi(p);
        if (v >= 20 && v <= 80) {
            pct0 = v;
        }
    }
    const int64_t n_expert = hp.n_expert;
    int64_t split = (n_expert * pct0 + 50) / 100;
    if (const char * c0 = getenv("GGML_TP_EXPERT_COUNT0")) {
        int64_t v = atoll(c0);
        if (v >= 1 && v < n_expert) {
            split = v;
        }
    }
    const int64_t e_beg = (rank == 0) ? 0 : split;
    const int64_t e_cnt = (rank == 0) ? split : (n_expert - split);
    if (e_cnt <= 0) {
        return false;
    }

    std::vector<uint32_t> moe_layers;
    size_t total_bytes = (n_expert * sizeof(float) + align - 1) & ~(align - 1);
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        const auto & l = model.layers[il];
        if (!l.ffn_up_exps || !l.ffn_down_exps || !l.ffn_up_exps->data || !l.ffn_down_exps->data) {
            continue;
        }
        if (l.ffn_up_exps->ne[2] != n_expert || l.ffn_down_exps->ne[2] != n_expert) {
            continue;
        }
        const size_t up_sz   = (size_t) l.ffn_up_exps->nb[2]   * (size_t) e_cnt;
        const size_t down_sz = (size_t) l.ffn_down_exps->nb[2] * (size_t) e_cnt;
        total_bytes += (up_sz   + align - 1) & ~(align - 1);
        total_bytes += (down_sz + align - 1) & ~(align - 1);
        moe_layers.push_back(il);
    }
    if (moe_layers.empty()) {
        return false;
    }

    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(dev, &free_b, &total_b);
    const char * m_env = getenv("LLAMA_TP_EXPERT_VRAM_MARGIN_MB");
    const size_t margin_b = (size_t)(m_env ? atoll(m_env) : 1280) << 20;
    const bool force_on = ev && atoi(ev) > 0;
    if (!force_on && (total_bytes + margin_b > free_b)) {
        fprintf(stderr, "nemochonk tp-ep: rank %d (%s): need %.0f MiB + %.0f MiB margin for %lld/%lld experts, only %.0f MiB free -> leaving experts on host\n",
                rank, ggml_backend_dev_name(dev), total_bytes / 1048576.0, margin_b / 1048576.0,
                (long long) e_cnt, (long long) n_expert, free_b / 1048576.0);
        if (rank == 0) {
            g_nemochonk_tp_exp_r0.store(0);
            llama_nemochonk_tp_init_prefill_maps(model, rank, nranks);
            return false;
        }
        if (g_nemochonk_tp_exp_r0.load() == 1) {
            GGML_ABORT("nemochonk tp-ep: rank 0 uploaded experts to VRAM but rank 1 lacked VRAM (adjust GGML_TP_EXPERT_PCT0 or set LLAMA_TP_EXPERT_VRAM=0)");
        }
        llama_nemochonk_tp_init_prefill_maps(model, rank, nranks);
        return false;
    }

    ggml_backend_buffer_t gpu_buf = ggml_backend_buft_alloc_buffer(buft, total_bytes);
    if (!gpu_buf) {
        fprintf(stderr, "nemochonk tp-ep: rank %d (%s): failed to allocate %.0f MiB VRAM buffer\n",
                rank, ggml_backend_dev_name(dev), total_bytes / 1048576.0);
        return false;
    }
    ggml_backend_buffer_set_usage(gpu_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_init_params ip = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        ggml_backend_buffer_free(gpu_buf);
        return false;
    }

    auto st = std::make_shared<llama_model_nemochonk::tp_exp_state>();
    st->ctx.reset(ctx);
    st->buf.reset(gpu_buf);
    st->e_beg = e_beg;
    st->e_cnt = e_cnt;

    uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(gpu_buf);
    size_t off = 0;

    // 1. Upload global -> local expert id lookup map (F32[n_expert])
    st->map = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert);
    ggml_set_name(st->map, "tp_exp_map");
    st->map->buffer = gpu_buf;
    st->map->data   = base + off;
    ggml_backend_buffer_init_tensor(gpu_buf, st->map);
    std::vector<float> hmap((size_t) n_expert, -1.0f);
    for (int64_t k = 0; k < e_cnt; ++k) {
        hmap[(size_t)(e_beg + k)] = (float) k;
    }
    ggml_backend_tensor_set(st->map, hmap.data(), 0, hmap.size() * sizeof(float));
    off = (off + n_expert * sizeof(float) + align - 1) & ~(align - 1);

    // 2. Upload each MoE layer's [e_beg, e_beg + e_cnt) slice of up and down experts to GPU VRAM.
    // Stage through a reusable anonymous-RAM buffer so file-backed mmap pointers never hit ROCm's
    // 4 KB page-by-page HtoD slow path (~30 MB/s -> ~15 GB/s, 5s total startup with mmap!).
    const int64_t t0 = ggml_time_ms();
    std::vector<char> stage;
    for (uint32_t il : moe_layers) {
        auto & l = model.layers[il];
        for (ggml_tensor * t : { l.ffn_up_exps, l.ffn_down_exps }) {
            const size_t stride = (size_t) t->nb[2];
            const size_t slice_bytes = stride * (size_t) e_cnt;
            const char * src_ptr = (const char *) t->data + (size_t) e_beg * stride;
            if (stage.size() < slice_bytes) {
                stage.resize(slice_bytes);
            }
            memcpy(stage.data(), src_ptr, slice_bytes);
            t->ne[2]  = e_cnt;
            t->nb[3]  = t->nb[2] * t->ne[2];
            t->buffer = gpu_buf;
            t->data   = base + off;
            ggml_backend_buffer_init_tensor(gpu_buf, t);
            ggml_backend_tensor_set(t, stage.data(), 0, slice_bytes);
            off = (off + slice_bytes + align - 1) & ~(align - 1);
        }
    }

    model.tp_exp = std::move(st);
    if (rank == 0) {
        g_nemochonk_tp_exp_r0.store(1);
    }
    size_t free_after = 0, total_after = 0;
    ggml_backend_dev_memory(dev, &free_after, &total_after);
    fprintf(stderr, "nemochonk tp-ep: rank %d (%s): uploaded %zu layers x [%lld..%lld) (%lld/%lld experts, %.1f MiB) in %.2f s (%.0f MiB VRAM free)\n",
            rank, ggml_backend_dev_name(dev), moe_layers.size(),
            (long long) e_beg, (long long)(e_beg + e_cnt), (long long) e_cnt, (long long) n_expert,
            total_bytes / 1048576.0, (ggml_time_ms() - t0) / 1000.0, free_after / 1048576.0);
    return true;
}

void llama_nemochonk_upcast_1d_bf16(llama_model_base & model_) {
    if (model_.arch != LLM_ARCH_NEMOCHONK) {
        return;
    }
    auto & model = static_cast<llama_model_nemochonk &>(model_);
    // Magnitude GGUFs store 1D norm/bias weights as BF16, which causes select_buft to fall back to CPU_Mapped
    // because CUDA/HIP binbcast rejects f32*bf16. Upcast them to F32 AND move them onto their layer's target
    // GPU buffer type so the graph does not shatter into ~290 CPU<->GPU splits!
    std::map<ggml_backend_buffer_type_t, std::vector<ggml_tensor *>> by_buft;
    auto check = [&](ggml_tensor * t, ggml_backend_dev_t pref_dev) {
        if (t && t->type == GGML_TYPE_BF16 && t->buffer && t->data && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1) {
            ggml_backend_buffer_type_t buft = pref_dev ? ggml_backend_dev_buffer_type(pref_dev) : nullptr;
            if (!buft) {
                buft = ggml_backend_buffer_get_type(t->buffer);
            }
            by_buft[buft].push_back(t);
        }
    };
    ggml_backend_dev_t out_dev = model.dev_output();
    check(model.output_norm,  out_dev);
    check(model.hc_head_read, out_dev);
    for (int il = 0; il < (int) model.layers.size(); ++il) {
        auto & l = model.layers[il];
        ggml_backend_dev_t dev = (il < (int) model.hparams.n_layer()) ? model.dev_layer(il) : out_dev;
        check(l.attn_norm,              dev);
        check(l.ffn_norm,               dev);
        check(l.ffn_pre_exp_norm,       dev);
        check(l.ffn_routed_norm,        dev);
        check(l.ssm_norm,               dev);
        check(l.indexer_q_norm,         dev);
        check(l.indexer_q_norm_b,       dev);
        check(l.indexer_k_norm,         dev);
        check(l.indexer_k_norm_b,       dev);
        check(l.nextn.enorm,            dev);
        check(l.nextn.hnorm,            dev);
        check(l.nextn.shared_head_norm, dev);
    }
    if (by_buft.empty()) {
        return;
    }
    size_t n_conv = 0;
    for (auto & [buft, vec] : by_buft) {
        const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(buft), 64);
        size_t total = 0;
        for (ggml_tensor * t : vec) {
            total += ((size_t) t->ne[0] * sizeof(float) + align - 1) & ~(align - 1);
        }
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, total);
        if (!buf) {
            continue;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf);
        size_t off = 0;
        std::vector<uint16_t> bf;
        std::vector<float> f32;
        for (ggml_tensor * t : vec) {
            const size_t n = (size_t) t->ne[0];
            bf.resize(n);
            f32.resize(n);
            ggml_backend_tensor_get(t, bf.data(), 0, n * sizeof(uint16_t));
            for (size_t i = 0; i < n; ++i) {
                uint32_t u = (uint32_t) bf[i] << 16;
                memcpy(&f32[i], &u, sizeof(float));
            }
            t->type  = GGML_TYPE_F32;
            t->nb[0] = sizeof(float);
            t->nb[1] = n * sizeof(float);
            t->nb[2] = t->nb[1];
            t->nb[3] = t->nb[2];
            t->buffer = buf;
            t->data   = base + off;
            ggml_backend_buffer_init_tensor(buf, t);
            ggml_backend_tensor_set(t, f32.data(), 0, n * sizeof(float));
            off += (n * sizeof(float) + align - 1) & ~(align - 1);
            n_conv++;
        }
        model.f32_norm_bufs.emplace_back(buf);
    }
    fprintf(stderr, "nemochonk: upcast %zu 1D BF16 norm/bias tensors to F32\n", n_conv);
}

//
// Portable Qwen4 PLE adapter public C API (`src/llama-ext.h`)
//

bool llama_nemochonk_ple_load(
        struct llama_model * model_,
        const char *         adapter_gguf_path,
        const char *         ple_table_path,
        float                adapter_scale,
        float                weight_scale_override) {
    if (!model_ || model_->arch != LLM_ARCH_NEMOCHONK || !adapter_gguf_path || !adapter_gguf_path[0]) {
        fprintf(stderr, "nemochonk ple: invalid model or adapter path\n");
        return false;
    }
    auto & model = *static_cast<llama_model_nemochonk *>(model_);
    auto st = std::make_shared<llama_model_nemochonk::ple_state>();
    std::string err;
    if (!st->load_from_gguf(model, adapter_gguf_path, ple_table_path ? ple_table_path : "", adapter_scale, weight_scale_override, err)) {
        fprintf(stderr, "nemochonk ple: load failed: %s\n", err.c_str());
        return false;
    }
    model.ple = std::move(st);
    return true;
}

bool llama_nemochonk_ple_set_scale(struct llama_model * model_, float adapter_scale) {
    if (!model_ || model_->arch != LLM_ARCH_NEMOCHONK) {
        return false;
    }
    auto & model = *static_cast<llama_model_nemochonk *>(model_);
    if (!model.ple || !model.ple->ready()) {
        return false;
    }
    return model.ple->set_scale(adapter_scale);
}

bool llama_nemochonk_ple_apply_dev_env(struct llama_model * model_) {
    if (!model_ || model_->arch != LLM_ARCH_NEMOCHONK) {
        return false;
    }
    auto & model = *static_cast<llama_model_nemochonk *>(model_);
    if (!model.ple || !model.ple->ready()) {
        return false;
    }
    return model.ple->apply_dev_env_scales();
}

bool llama_nemochonk_ple_clone_for_tp(struct llama_model * dst_rank1_, const struct llama_model * src_rank0_) {
    if (!dst_rank1_ || !src_rank0_ ||
            dst_rank1_->arch != LLM_ARCH_NEMOCHONK || src_rank0_->arch != LLM_ARCH_NEMOCHONK) {
        return false;
    }
    auto & dst = *static_cast<llama_model_nemochonk *>(dst_rank1_);
    const auto & src = *static_cast<const llama_model_nemochonk *>(src_rank0_);
    if (!src.ple || !src.ple->ready()) {
        return false;
    }
    auto st = std::make_shared<llama_model_nemochonk::ple_state>();
    std::string err;
    if (!st->clone_weights_from(dst, *src.ple, err)) {
        fprintf(stderr, "nemochonk ple: TP rank-1 clone failed: %s\n", err.c_str());
        return false;
    }
    dst.ple = std::move(st);
    return true;
}
