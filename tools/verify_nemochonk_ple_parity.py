#!/usr/bin/env python3
"""Generate parity fixtures from Python reference implementations and run test-nemochonk-ple.

Verifies all 5 handoff §7 criteria on both early checkpoints (step0500 and step0080):
  1. hash-parity           (12+ diverse docs + bit-63-set py_remainder stress)
  2. gather-parity         (flat FP8 + GGUF F32 + GGUF Q5_1)
  3. reader-parity         (step0500 AND step0080, layer_3 & layer_16, prefill T=32 & decode T=1)
  4. prefill-decode-parity (synthetic 16-layer NemoChonk: 32 vs 28+4, rollback, n_seqs=2)
  5. zero-scale-parity     (synthetic 16-layer NemoChonk: scale=0 exact match, scale=1 active)
"""
from __future__ import annotations

import argparse
import itertools
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))
import gguf  # noqa: E402

REF_DIR = Path(r"C:\Users\Chris\Documents\LLM Output\nemochonk-ngram-transfer")
SMOKE_DIR = REF_DIR / "colab_smoke_test"
sys.path.insert(0, str(SMOKE_DIR))

from engram_reader import WideResidualEngramReader  # noqa: E402
from extract_qwen_ple import (  # noqa: E402
    QWEN_EOS_TOKEN_ID,
    QWEN_LAYER_MULTIPLIERS,
    HostPLETable,
    compute_qwen_ngram_layout,
)
from tokenizers import Tokenizer  # noqa: E402

DEFAULT_QWEN_TOK = REF_DIR / "tokenizers_cache" / "qwen4_tokenizer.json"
DEFAULT_STEP500_PT = REF_DIR / "colab_results" / "full_50m" / "reader_step_0500.pt"
DEFAULT_STEP500_GGUF = REF_DIR / "colab_results" / "full_50m" / "nemochonk-ple-step0500.gguf"
DEFAULT_STEP080_PT = REF_DIR / "colab_results" / "transferred_reader_final.pt"
DEFAULT_STEP080_GGUF = REF_DIR / "colab_results" / "nemochonk-ple-step0080.gguf"


def hash_trigrams_to_rows_py(
    trigrams: torch.Tensor,
    layer_multipliers: tuple[int, int, int],
    head_vocab_sizes: tuple[int, ...],
    head_offsets: tuple[int, ...],
) -> torch.Tensor:
    """Exact copy of CausalDualTokenizer.hash_trigrams_to_rows (engram.py::_hash_input_ids)."""
    t2 = trigrams[..., 0].to(torch.int64)
    t1 = trigrams[..., 1].to(torch.int64)
    t0 = trigrams[..., 2].to(torch.int64)
    m = torch.tensor(layer_multipliers, dtype=torch.int64)
    vs = torch.tensor(head_vocab_sizes, dtype=torch.int64)
    off = torch.tensor(head_offsets, dtype=torch.int64)
    h = len(head_vocab_sizes) // 2

    mixed_bi = torch.bitwise_xor(t0 * m[0], t1 * m[1])
    mixed_tri = torch.bitwise_xor(mixed_bi, t2 * m[2])
    bi_rows = torch.remainder(mixed_bi.unsqueeze(-1), vs[:h]) + off[:h]
    tri_rows = torch.remainder(mixed_tri.unsqueeze(-1), vs[h:]) + off[h:]
    return torch.cat([bi_rows, tri_rows], dim=-1)


def build_synthetic_tekken_vocab_gguf(out_path: Path, pieces: list[bytes], special_off: int = 1000) -> dict[bytes, int]:
    """Build a minimal GPT2-BPE Tekken-style vocab GGUF where token ids >= special_off hold our test byte pieces."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}

    def enc_bytes(raw: bytes) -> str:
        return "".join(b2u[b] for b in raw)

    tokens: list[str] = []
    token_types: list[int] = []
    for i in range(special_off):
        if i == 0:
            tokens.append("<unk>")
        elif i == 1:
            tokens.append("<s>")
        elif i == 2:
            tokens.append("</s>")
        else:
            tokens.append(f"<ctrl_{i}>")
        token_types.append(3)  # LLAMA_TOKEN_TYPE_CONTROL

    piece_to_id: dict[bytes, int] = {}
    for b in range(256):
        raw = bytes([b])
        piece_to_id[raw] = len(tokens)
        tokens.append(enc_bytes(raw))
        token_types.append(1)  # NORMAL

    for raw in pieces:
        if raw in piece_to_id:
            continue
        piece_to_id[raw] = len(tokens)
        tokens.append(enc_bytes(raw))
        token_types.append(1)

    w = gguf.GGUFWriter(str(out_path), "nemochonk")
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "tekken")
    w.add_token_list(tokens)
    w.add_token_types(token_types)
    w.add_key_value("tokenizer.ggml.scores", [0.0] * len(tokens), gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.FLOAT32)
    w.add_key_value("tokenizer.ggml.merges", ["a b"], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING)
    w.add_uint32("tokenizer.ggml.bos_token_id", 1)
    w.add_uint32("tokenizer.ggml.eos_token_id", 2)
    w.add_uint32("tokenizer.ggml.unknown_token_id", 0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return piece_to_id


def chunk_bytes_to_pieces(raw: bytes, max_len: int = 4) -> list[bytes]:
    out: list[bytes] = []
    i = 0
    step = 1
    while i < len(raw):
        sz = min(step, len(raw) - i)
        out.append(raw[i : i + sz])
        i += sz
        step = (step % max_len) + 1
    return out


def generate_hash_fixture(out_dir: Path, qwen_tok_path: Path) -> tuple[Path, Path, Path]:
    q_tok = Tokenizer.from_file(str(qwen_tok_path))
    if hasattr(q_tok, "compile"):
        q_tok = q_tok.compile()

    head_vocab_sizes, head_offsets, _ = compute_qwen_ngram_layout(10_000_000, 16, 512)

    test_docs: list[tuple[str, list[bytes | int]]] = [
        ("english_prose", chunk_bytes_to_pieces(b"The capital of France is Paris, and the Eiffel Tower rises above the Seine river.")),
        ("python_code", chunk_bytes_to_pieces(b"def fibonacci(n: int) -> int:\n    return n if n <= 1 else fibonacci(n - 1) + fibonacci(n - 2)\n")),
        ("cpp_code", chunk_bytes_to_pieces(b"for (int i = 0; i < n; ++i) { sum += arr[i] * 2; } // O(n)")),
        ("json_blob", chunk_bytes_to_pieces(b'{"key": "value", "nums": [1, 2, 3, 42], "ok": true, "nested": {"a": null}}')),
        ("cjk_text", chunk_bytes_to_pieces("你好世界！今天天气真好，我们去吃拉面吧。".encode("utf-8"), max_len=2)),
        ("french_german", chunk_bytes_to_pieces("L'été à Paris est très agréable; Größe, Straße, naïve façade.".encode("utf-8"), max_len=3)),
        ("emoji_split_bytes", [b"Hi "] + [bytes([b]) for b in "🚀🎉🔥👨‍💻".encode("utf-8")] + [b" end!"]),
        ("contractions", chunk_bytes_to_pieces(b"I don't think we won't; it's they're I'm we'll she'd you've.")),
        ("whitespace_runs", chunk_bytes_to_pieces(b"   \t\t\n\n  foo   \r\n\tbar\n\n\nbaz   ")),
        ("special_resets", [1, b"Hello world!"] + [2, 1] + chunk_bytes_to_pieces(b"Second segment after EOS/BOS.") + [2] + chunk_bytes_to_pieces(b"Third.")),
        ("numbers_punct", chunk_bytes_to_pieces(b"3.1415926535 0xDEADBEEF 123-456-7890 (a+b)*(c-d)==0?1:2")),
        ("leading_spaces_utf8", chunk_bytes_to_pieces("  é  à  ü  中  日  한  ".encode("utf-8"), max_len=1)),
    ]

    prompt_pieces_0 = chunk_bytes_to_pieces(b"The capital of France is Paris, famous for art and history. ")
    prompt_pieces_1 = chunk_bytes_to_pieces(b"def quick_sort(arr): return arr if len(arr) <= 1 else arr ")

    all_pieces: list[bytes] = []
    for _, items in test_docs:
        for it in items:
            if isinstance(it, bytes):
                all_pieces.append(it)
    all_pieces.extend(prompt_pieces_0 + prompt_pieces_1)

    tekken_gguf = out_dir / "synthetic_tekken_vocab.gguf"
    piece_to_id = build_synthetic_tekken_vocab_gguf(tekken_gguf, all_pieces, special_off=1000)
    id_to_bytes = {v: k for k, v in piece_to_id.items()}

    def align_exact_py(tok_ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        tris = np.full((len(tok_ids), 3), QWEN_EOS_TOKEN_ID, dtype=np.int64)
        buf = bytearray()
        for t, tid in enumerate(tok_ids):
            if tid < 1000:
                buf.clear()
                tris[t] = (QWEN_EOS_TOKEN_ID, QWEN_EOS_TOKEN_ID, QWEN_EOS_TOKEN_ID)
                continue
            buf.extend(id_to_bytes[tid])
            eff = bytes(buf)
            while eff:
                try:
                    text = eff.decode("utf-8", errors="strict")
                    break
                except UnicodeDecodeError as e:
                    eff = eff[: e.start]
            else:
                tris[t] = (QWEN_EOS_TOKEN_ID, QWEN_EOS_TOKEN_ID, QWEN_EOS_TOKEN_ID)
                continue
            if not text:
                tris[t] = (QWEN_EOS_TOKEN_ID, QWEN_EOS_TOKEN_ID, QWEN_EOS_TOKEN_ID)
                continue
            qids = q_tok.encode(text, add_special_tokens=False).ids
            q0 = qids[-1] if len(qids) >= 1 else QWEN_EOS_TOKEN_ID
            q1 = qids[-2] if len(qids) >= 2 else QWEN_EOS_TOKEN_ID
            q2 = qids[-3] if len(qids) >= 3 else QWEN_EOS_TOKEN_ID
            tris[t] = (q2, q1, q0)
        rows = hash_trigrams_to_rows_py(
            torch.from_numpy(tris), QWEN_LAYER_MULTIPLIERS, head_vocab_sizes, head_offsets
        ).numpy().astype(np.int64)
        return tris, rows

    rng = np.random.default_rng(12345)
    direct_tris: list[tuple[int, int, int]] = [
        (QWEN_EOS_TOKEN_ID, QWEN_EOS_TOKEN_ID, QWEN_EOS_TOKEN_ID),
        (0, 0, 0),
        (1, 2, 3),
    ]
    found_neg_bi = 0
    found_neg_tri = 0
    m0, m1, m2 = QWEN_LAYER_MULTIPLIERS
    while found_neg_bi < 16 or found_neg_tri < 16:
        # Use large token IDs so uint64/int64 multiplication genuinely sets bit 63 (testing signed py_remainder vs unsigned %)
        t0, t1, t2 = int(rng.integers(400_000, 1_000_000)), int(rng.integers(400_000, 1_000_000)), int(rng.integers(400_000, 1_000_000))
        p0 = (t2 * m0) & 0xFFFFFFFFFFFFFFFF
        p1 = (t1 * m1) & 0xFFFFFFFFFFFFFFFF
        p2 = (t0 * m2) & 0xFFFFFFFFFFFFFFFF
        bi = p0 ^ p1
        tri = p0 ^ p1 ^ p2
        if (bi >> 63) and found_neg_bi < 16:
            direct_tris.append((t0, t1, t2))
            found_neg_bi += 1
        elif (tri >> 63) and found_neg_tri < 16:
            direct_tris.append((t0, t1, t2))
            found_neg_tri += 1
    direct_tris_np = np.array(direct_tris, dtype=np.int64)
    direct_rows_np = hash_trigrams_to_rows_py(
        torch.from_numpy(direct_tris_np), QWEN_LAYER_MULTIPLIERS, head_vocab_sizes, head_offsets
    ).numpy().astype(np.int64)

    hash_bin = out_dir / "hash_parity.bin"
    with open(hash_bin, "wb") as f:
        f.write(struct.pack("<II", 0x4E504C48, len(direct_tris)))
        for i in range(len(direct_tris)):
            f.write(direct_tris_np[i].astype("<i8").tobytes())
            f.write(direct_rows_np[i].astype("<i8").tobytes())
        f.write(struct.pack("<I", len(test_docs)))
        for name, items in test_docs:
            tok_ids = [it if isinstance(it, int) else piece_to_id[it] for it in items]
            tris, rows = align_exact_py(tok_ids)
            nb = name.encode("utf-8")
            f.write(struct.pack("<I", len(nb)) + nb)
            f.write(struct.pack("<I", len(tok_ids)))
            f.write(np.array(tok_ids, dtype="<i4").tobytes())
            f.write(tris.astype("<i8").tobytes())
            f.write(rows.astype("<i8").tobytes())

    p0_ids = ([1] + [piece_to_id[b] for b in prompt_pieces_0])[:32]
    p1_ids = ([1] + [piece_to_id[b] for b in prompt_pieces_1])[:32]
    while len(p0_ids) < 32:
        p0_ids.append(piece_to_id[b"a"])
    while len(p1_ids) < 32:
        p1_ids.append(piece_to_id[b"b"])
    bogus_ids = [piece_to_id[b"z"], piece_to_id[b"x"], piece_to_id[b"y"], piece_to_id[b"q"]]
    tokens_bin = out_dir / "prompts_32.bin"
    with open(tokens_bin, "wb") as f:
        f.write(struct.pack("<II", 0x4E504C54, 3))
        for arr in (p0_ids, p1_ids, bogus_ids):
            f.write(struct.pack("<I", len(arr)))
            f.write(np.array(arr, dtype="<i4").tobytes())

    print(f"[fixtures] hash_parity.bin: {len(direct_tris)} direct (32 bit-63-set) + {len(test_docs)} docs")
    return tekken_gguf, hash_bin, tokens_bin


def generate_gather_fixture(out_dir: Path) -> tuple[Path, Path, Path, Path]:
    num_rows = 4096
    d_head = 128
    n_heads = 16
    wscale = 0.03125
    n_tokens = 64

    rng = np.random.default_rng(7)
    raw_fp8 = rng.integers(0, 256, size=(num_rows, d_head), dtype=np.uint8)
    raw_fp8[raw_fp8 == 0x7F] = 0x7E
    raw_fp8[raw_fp8 == 0xFF] = 0xFE
    for i in range(128):
        raw_fp8[0, i] = i if i != 0x7F else 0x00
        raw_fp8[1, i] = (128 + i) if (128 + i) != 0xFF else 0x80

    fp8_dir = out_dir / "synth_ple_pkg"
    fp8_dir.mkdir(parents=True, exist_ok=True)
    fp8_path = fp8_dir / "ple_table.bin"
    raw_fp8.tofile(fp8_path)

    head_sizes = [num_rows // 16 - 1 - 2 * i for i in range(16)]
    head_offsets = list(itertools.accumulate(head_sizes[:-1], initial=0))
    torch.save({
        "repo_id": "synthetic/gather_test",
        "bin_filename": fp8_path.name,
        "storage_dtype": "float8_e4m3fn",
        "num_rows": num_rows,
        "calc_padded_rows": num_rows,
        "d_head": d_head,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_heads": n_heads,
        "d_mem": n_heads * d_head,
        "eos_token_id": QWEN_EOS_TOKEN_ID,
        "layer_multipliers": torch.tensor(QWEN_LAYER_MULTIPLIERS, dtype=torch.int64),
        "ngram_heads_vocab_sizes": torch.tensor(head_sizes, dtype=torch.int64),
        "ngram_heads_offsets": torch.tensor(head_offsets, dtype=torch.int64),
        "weight_scale": torch.tensor(wscale, dtype=torch.float32),
        "empirical_rms": 1.0,
    }, fp8_dir / "ple_meta.pt")

    row_ids = rng.integers(0, num_rows, size=(n_tokens, n_heads), dtype=np.int64)
    row_ids[0, 0] = 0
    row_ids[0, 1] = 1
    tbl = HostPLETable(fp8_dir, condition="transferred", load_to_ram=True)
    exp_fp8 = tbl.lookup(torch.from_numpy(row_ids).unsqueeze(0), device="cpu", dtype=torch.bfloat16)[0].float().numpy()

    f32_data = (rng.standard_normal((num_rows, d_head)) * 0.1).astype(np.float32)
    gguf_f32_path = out_dir / "synth_ple_f32.gguf"
    wf = gguf.GGUFWriter(str(gguf_f32_path), "qwen4exp")
    wf.add_tensor("per_layer_token_embd.weight", f32_data)
    wf.write_header_to_file()
    wf.write_kv_data_to_file()
    wf.write_tensors_to_file()
    wf.close()
    exp_f32 = f32_data[row_ids].reshape(n_tokens, n_heads, d_head)

    q51_bytes = gguf.quants.quantize(f32_data, gguf.GGMLQuantizationType.Q5_1)
    f32_deq = gguf.quants.dequantize(q51_bytes, gguf.GGMLQuantizationType.Q5_1).astype(np.float32)
    gguf_q51_path = out_dir / "synth_ple_q51.gguf"
    wq = gguf.GGUFWriter(str(gguf_q51_path), "qwen4exp")
    wq.add_tensor("per_layer_token_embd.weight", q51_bytes, raw_dtype=gguf.GGMLQuantizationType.Q5_1)
    wq.write_header_to_file()
    wq.write_kv_data_to_file()
    wq.write_tensors_to_file()
    wq.close()
    exp_q51 = f32_deq[row_ids].reshape(n_tokens, n_heads, d_head)

    gather_bin = out_dir / "gather_parity.bin"
    with open(gather_bin, "wb") as f:
        f.write(struct.pack("<IQIIfI", 0x4E504C47, num_rows, d_head, n_heads, wscale, n_tokens))
        f.write(row_ids.astype("<i8").tobytes())
        f.write(exp_fp8.astype("<f4").tobytes())
        f.write(exp_f32.astype("<f4").tobytes())
        f.write(exp_q51.astype("<f4").tobytes())

    print(f"[fixtures] gather_parity.bin: {num_rows}x{d_head} FP8/F32/Q5_1, {n_tokens} tokens")
    return fp8_path, gguf_f32_path, gguf_q51_path, gather_bin


def generate_reader_fixture(out_path: Path, pt_path: Path) -> None:
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    state = ckpt["readers_state_dict"]
    cfg = ckpt.get("reader_config") or {}
    layers = cfg.get("injection_layers", [3, 16])
    d_model = int(cfg.get("d_model", 3072))
    d_mem = int(cfg.get("d_mem", 2048))
    num_streams = int(cfg.get("num_streams", 3))
    num_branches = int(cfg.get("num_branches", 4))
    conv_k = int(cfg.get("conv_kernel_size", 4))
    rms_eps = 1e-6

    torch.manual_seed(42)
    cases = []
    for s_idx, layer_id in enumerate(layers):
        prefix = f"layer_{layer_id}."
        sub_sd = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        assert sub_sd, f"No weights for {prefix} in {pt_path}"

        reader_bf16 = WideResidualEngramReader(
            d_model=d_model, d_mem=d_mem, num_streams=num_streams,
            num_branches=num_branches, conv_kernel_size=conv_k,
        ).to(torch.bfloat16)
        reader_bf16.load_state_dict({k: v.to(torch.bfloat16) for k, v in sub_sd.items()}, strict=True)
        reader_bf16.eval()

        # Exact FP32 reference using GGUF-stored weights (BF16-rounded w_v/w_k and bf16-rounded softmax read_w)
        w_v_f = sub_sd["w_v.weight"].to(torch.bfloat16).float()
        w_k_f = [sub_sd[f"w_k.{r}.weight"].to(torch.bfloat16).float() for r in range(num_branches)]
        conv_w_f = sub_sd["ple_conv.weight"].float()
        conv_n_f = sub_sd["ple_conv_norm.weight"].float()
        rw_f = torch.softmax(sub_sd["stream_read_logit"].float(), dim=0).to(torch.bfloat16).float()
        nh_w_f = sub_sd["norm_h.weight"].float()
        nk_w_f = [sub_sd[f"norm_k.{r}.weight"].float() for r in range(num_branches)]
        gb_f = sub_sd["gate_bias"].float()
        ws_f = sub_sd["stream_write_scale"].float()

        for n_tokens in (32, 1):
            streams_pt = torch.randn(1, n_tokens, num_streams, d_model, dtype=torch.float32) * 0.5
            # For T=32 prefill, left-pad history is 0 (exact match to WideResidualEngramReader).
            # For T=1 decode, provide real non-zero 3-slot history to test causal conv1d history taps!
            if n_tokens == 1:
                ple_win_pt = torch.randn(1, n_tokens + conv_k - 1, d_mem, dtype=torch.float32) * 0.5
                ple_cur_pt = ple_win_pt[:, conv_k - 1 :, :]
            else:
                ple_cur_pt = torch.randn(1, n_tokens, d_mem, dtype=torch.float32) * 0.5
                ple_win_pt = F.pad(ple_cur_pt.transpose(1, 2), (conv_k - 1, 0)).transpose(1, 2)

            with torch.no_grad():
                # BF16 reference (exact training module forward: FP32 streams preserved per engram_reader.py:144, BF16 ple_vec & weights)
                if n_tokens == 1:
                    out_bf16 = reader_bf16(
                        torch.cat([torch.zeros(1, conv_k - 1, num_streams * d_model, dtype=torch.float32),
                                   streams_pt.reshape(1, 1, num_streams * d_model)], dim=1),
                        ple_win_pt.to(torch.bfloat16),
                    )[:, -1:, :].reshape(1, 1, num_streams, d_model).float()
                else:
                    out_bf16 = reader_bf16(
                        streams_pt.reshape(1, n_tokens, num_streams * d_model),
                        ple_cur_pt.to(torch.bfloat16),
                    ).reshape(1, n_tokens, num_streams, d_model).float()

                # FP32 reference (matches C++ F32 graph with BF16 w_vk; GGML CPU mul_mat(BF16, F32) casts mem to BF16)
                x_c = ple_win_pt.transpose(1, 2)
                conv = F.conv1d(x_c, conv_w_f, groups=d_mem).transpose(1, 2)
                cnorm = F.rms_norm(conv, (d_mem,), conv_n_f, rms_eps)
                mem = ple_cur_pt + 0.25 * F.silu(cnorm)
                mem_q = mem.to(torch.bfloat16).float()

                h = (streams_pt * rw_f.view(1, 1, num_streams, 1)).sum(dim=2)
                nh = F.rms_norm(h, (d_model,), nh_w_f, rms_eps)
                v = F.linear(mem_q, w_v_f)
                gates = []
                inv_sq = 1.0 / (d_model ** 0.5)
                for r in range(num_branches):
                    kr = F.linear(mem_q, w_k_f[r])
                    nkr = F.rms_norm(kr, (d_model,), nk_w_f[r], rms_eps)
                    gates.append(torch.sigmoid((nh * nkr).sum(dim=-1) * inv_sq + gb_f[r]))
                avg_gate = torch.stack(gates, dim=-1).mean(dim=-1, keepdim=True)
                delta = v * avg_gate
                out_fp32 = streams_pt + delta.unsqueeze(2) * ws_f.view(1, 1, num_streams, 1)

            # GGML layout:
            #   streams: [S, D * T] -> C-order (T, D, S)
            #   ple_cur: [M, T]     -> C-order (T, M)
            #   ple_win: [T+K-1, M] -> C-order (M, T+K-1)
            st_ggml = streams_pt[0].permute(0, 2, 1).contiguous().numpy()
            pc_ggml = ple_cur_pt[0].contiguous().numpy()
            cv_ggml = ple_win_pt[0].transpose(0, 1).contiguous().numpy()
            ob_ggml = out_bf16[0].permute(0, 2, 1).contiguous().numpy()
            of_ggml = out_fp32[0].permute(0, 2, 1).contiguous().numpy()
            cases.append((s_idx, n_tokens, conv_k, num_streams, d_model, d_mem, st_ggml, pc_ggml, cv_ggml, ob_ggml, of_ggml))

    with open(out_path, "wb") as f:
        f.write(struct.pack("<II", 0x4E504C52, len(cases)))
        for s_idx, n_tokens, conv_k, num_streams, d_model, d_mem, st, pc, cv, ob, of in cases:
            f.write(struct.pack("<IIIIII", s_idx, n_tokens, conv_k, num_streams, d_model, d_mem))
            f.write(st.astype("<f4").tobytes())
            f.write(pc.astype("<f4").tobytes())
            f.write(cv.astype("<f4").tobytes())
            f.write(ob.astype("<f4").tobytes())
            f.write(of.astype("<f4").tobytes())

    print(f"[fixtures] {out_path.name}: {len(cases)} reader cases")


def build_synthetic_adapter_for_small_table(src_adapter: Path, out_adapter: Path, num_rows: int = 4096) -> None:
    """Clone step0500 adapter with tiny head_vocab_sizes <= 4096 so end-to-end CPU tests don't need a 20 GiB file."""
    r = gguf.GGUFReader(str(src_adapter))
    arch = r.get_field("general.architecture").contents()
    w = gguf.GGUFWriter(str(out_adapter), arch)

    head_sizes = [num_rows // 16 - 1 - 2 * i for i in range(16)]
    head_offsets = list(itertools.accumulate(head_sizes[:-1], initial=0))
    overrides = {
        "nemochonk_ple.ple_num_rows": (num_rows, gguf.GGUFValueType.UINT64),
        "nemochonk_ple.ple_head_vocab_sizes": (head_sizes, (gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)),
        "nemochonk_ple.ple_head_offsets": (head_offsets, (gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)),
        "nemochonk_ple.ple_weight_scale": (0.03125, gguf.GGUFValueType.FLOAT32),
    }

    for k, field in r.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        if k in overrides:
            val, vtype = overrides[k]
            if isinstance(vtype, tuple):
                w.add_key_value(k, val, vtype[0], vtype[1])
            else:
                w.add_key_value(k, val, vtype)
            continue
        ftype = field.types[0]
        if ftype == gguf.GGUFValueType.ARRAY:
            w.add_key_value(k, field.contents(), ftype, field.types[1])
        else:
            w.add_key_value(k, field.contents(), ftype)

    for t in r.tensors:
        w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"[fixtures] {out_adapter.name}: cloned with ple.num_rows={num_rows}")


def build_synthetic_nemochonk_gguf(out_path: Path, tekken_gguf: Path) -> None:
    """Build a small 16-layer LLM_ARCH_NEMOCHONK GGUF with d_model=3072 so both il=1 and il=14 execute."""
    tr = gguf.GGUFReader(str(tekken_gguf))
    tokens = tr.get_field("tokenizer.ggml.tokens").contents()
    token_types = tr.get_field("tokenizer.ggml.token_type").contents()
    n_vocab = len(tokens)

    n_layer = 16
    n_embd = 3072
    n_stream = 3
    n_head = 16
    head_dim = 64
    ssm_h = 2
    ssm_d = 128 * ssm_h
    ssm_v = 64 * ssm_h
    ssm_r = 3
    ssm_k = 4
    idx_h = 4
    idx_d = 64
    n_exp = 4
    n_exp_used = 2
    latent = 64
    n_ff_dense = 256
    n_ff_exp = 64

    kv_arr = [1 if i in (3, 7, 12) else 0 for i in range(n_layer)]
    ff_arr = [n_ff_dense if i in (0, 1) else 0 for i in range(n_layer)]
    ff_exp_arr = [n_ff_exp if i >= 3 else 0 for i in range(n_layer)]

    w = gguf.GGUFWriter(str(out_path), "nemochonk")
    w.add_uint32("nemochonk.context_length", 256)
    w.add_uint32("nemochonk.embedding_length", n_embd)
    w.add_uint32("nemochonk.block_count", n_layer)
    w.add_uint32("nemochonk.attention.head_count", n_head)
    w.add_key_value("nemochonk.attention.head_count_kv", kv_arr, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
    w.add_uint32("nemochonk.attention.key_length", head_dim)
    w.add_uint32("nemochonk.attention.value_length", head_dim)
    w.add_float32("nemochonk.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_float32("nemochonk.attention.layer_norm_epsilon", 1e-6)
    w.add_uint32("nemochonk.attention.indexer.head_count", idx_h)
    w.add_uint32("nemochonk.attention.indexer.key_length", idx_d)
    w.add_uint32("nemochonk.attention.indexer.top_k", 2048)
    w.add_float32("nemochonk.rope.freq_base", 10000.0)
    w.add_uint32("nemochonk.ssm.conv_kernel", ssm_k)
    w.add_uint32("nemochonk.ssm.inner_size", ssm_v)
    w.add_uint32("nemochonk.ssm.state_size", 128)
    w.add_uint32("nemochonk.ssm.time_step_rank", ssm_h)
    w.add_uint32("nemochonk.ssm.group_count", ssm_h)
    w.add_uint32("nemochonk.hyper_connection.count", n_stream)
    w.add_uint32("nemochonk.moe_latent_size", latent)
    w.add_uint32("nemochonk.expert_shared_count", 1)
    w.add_uint32("nemochonk.expert_count", n_exp)
    w.add_uint32("nemochonk.expert_used_count", n_exp_used)
    w.add_float32("nemochonk.expert_weights_scale", 2.5)
    w.add_bool("nemochonk.expert_weights_norm", True)
    w.add_uint32("nemochonk.expert_gating_func", 2)
    w.add_string("nemochonk.router_bias_space", "logit")
    w.add_key_value("nemochonk.feed_forward_length", ff_arr, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
    w.add_key_value("nemochonk.expert_feed_forward_length", ff_exp_arr, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)

    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "tekken")
    w.add_token_list(tokens)
    w.add_token_types(token_types)
    w.add_key_value("tokenizer.ggml.scores", [0.0] * n_vocab, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.FLOAT32)
    w.add_key_value("tokenizer.ggml.merges", ["a b"], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING)
    w.add_uint32("tokenizer.ggml.bos_token_id", 1)
    w.add_uint32("tokenizer.ggml.eos_token_id", 2)
    w.add_uint32("tokenizer.ggml.unknown_token_id", 0)

    rng = np.random.default_rng(99)

    def tf(shape: tuple[int, ...], scale: float = 0.02, dtype=np.float16) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(dtype)

    def ones(shape: tuple[int, ...]) -> np.ndarray:
        return np.ones(shape, dtype=np.float32)

    def zeros(shape: tuple[int, ...]) -> np.ndarray:
        return np.zeros(shape, dtype=np.float32)

    hc_init = np.full((n_stream,), 1.0 / n_stream, dtype=np.float32)
    w.add_tensor("token_embd.weight", tf((n_vocab, n_embd), 0.1, np.float16))
    w.add_tensor("output.weight", tf((n_vocab, n_embd), 0.02, np.float16))
    w.add_tensor("output_norm.weight", ones((n_embd,)))
    w.add_tensor("hc_head_read.weight", hc_init)

    for i in range(n_layer):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", ones((n_embd,)))
        w.add_tensor(p + "hc_attn_read.weight", hc_init)
        w.add_tensor(p + "hc_attn_write.weight", hc_init)
        w.add_tensor(p + "hc_attn_mix.weight", np.eye(n_stream, dtype=np.float32))

        if kv_arr[i] == 0:
            w.add_tensor(p + "attn_q.weight", tf((ssm_d, n_embd)))
            w.add_tensor(p + "attn_k.weight", tf((ssm_d * ssm_r, n_embd)))
            w.add_tensor(p + "attn_v.weight", tf((ssm_v * ssm_r, n_embd)))
            w.add_tensor(p + "attn_output.weight", tf((n_embd, ssm_v)))
            w.add_tensor(p + "attn_gate.weight", tf((ssm_v, n_embd)))
            w.add_tensor(p + "ssm_conv1d.weight", tf((ssm_d + ssm_r * (ssm_d + ssm_v), ssm_k), 0.05, np.float32))
            w.add_tensor(p + "ssm_alpha.weight", tf((ssm_h, n_embd), 0.02, np.float32))
            w.add_tensor(p + "ssm_beta.weight", tf((ssm_h * ssm_r, n_embd), 0.02, np.float32))
            w.add_tensor(p + "ssm_a.weight", np.full((ssm_h,), -0.5, dtype=np.float32))
            w.add_tensor(p + "ssm_dt.bias", np.zeros((ssm_h,), dtype=np.float32))
            w.add_tensor(p + "ssm_norm.weight", ones((ssm_v,)))
        else:
            w.add_tensor(p + "attn_q.weight", tf((n_head * head_dim, n_embd)))
            w.add_tensor(p + "attn_k.weight", tf((head_dim, n_embd)))
            w.add_tensor(p + "attn_v.weight", tf((head_dim, n_embd)))
            w.add_tensor(p + "attn_output.weight", tf((n_embd, n_head * head_dim)))
            w.add_tensor(p + "indexer.q_norm.weight", ones((n_embd,)))
            w.add_tensor(p + "indexer.q_norm.bias", zeros((n_embd,)))
            w.add_tensor(p + "indexer.k_norm.weight", ones((idx_d,)))
            w.add_tensor(p + "indexer.k_norm.bias", zeros((idx_d,)))
            w.add_tensor(p + "indexer.attn_q_b.weight", tf((idx_d * idx_h, n_embd)))
            w.add_tensor(p + "indexer.attn_k.weight", tf((idx_d, n_embd)))
            w.add_tensor(p + "indexer.proj.weight", tf((idx_h, n_embd)))

        if ff_arr[i] == 0 and ff_exp_arr[i] == 0:
            continue

        w.add_tensor(p + "ffn_norm.weight", ones((n_embd,)))
        w.add_tensor(p + "hc_ffn_read.weight", hc_init)
        w.add_tensor(p + "hc_ffn_write.weight", hc_init)
        w.add_tensor(p + "hc_ffn_mix.weight", np.eye(n_stream, dtype=np.float32))

        if ff_exp_arr[i] == 0:
            w.add_tensor(p + "ffn_up.weight", tf((ff_arr[i], n_embd)))
            w.add_tensor(p + "ffn_down.weight", tf((n_embd, ff_arr[i])))
        else:
            w.add_tensor(p + "hc_moe_read.weight", hc_init)
            w.add_tensor(p + "ffn_pre_exp_norm.weight", ones((n_embd,)))
            w.add_tensor(p + "ffn_gate_inp.weight", tf((n_exp, n_embd), 0.02, np.float32))
            w.add_tensor(p + "exp_probs_b.bias", zeros((n_exp,)))
            w.add_tensor(p + "ffn_latent_down.weight", tf((latent, n_embd)))
            w.add_tensor(p + "ffn_latent_up.weight", tf((n_embd, latent)))
            w.add_tensor(p + "ffn_routed_norm.weight", ones((latent,)))
            w.add_tensor(p + "ffn_up_exps.weight", tf((n_exp, ff_exp_arr[i], latent)))
            w.add_tensor(p + "ffn_down_exps.weight", tf((n_exp, latent, ff_exp_arr[i])))
            w.add_tensor(p + "ffn_up_shexp.weight", tf((ff_exp_arr[i], n_embd)))
            w.add_tensor(p + "ffn_down_shexp.weight", tf((n_embd, ff_exp_arr[i])))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"[fixtures] {out_path.name}: {out_path.stat().st_size / (1024*1024):.1f} MiB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, required=True, help="Path to test-nemochonk-ple executable")
    ap.add_argument("--out", type=Path, required=True, help="Directory for generated fixtures")
    ap.add_argument("--skip-generate", action="store_true")
    args = ap.parse_args()

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    tekken_gguf = out_dir / "synthetic_tekken_vocab.gguf"
    hash_bin = out_dir / "hash_parity.bin"
    tokens_bin = out_dir / "prompts_32.bin"
    fp8_path = out_dir / "synth_ple_pkg" / "ple_table.bin"
    gguf_f32_path = out_dir / "synth_ple_f32.gguf"
    gguf_q51_path = out_dir / "synth_ple_q51.gguf"
    gather_bin = out_dir / "gather_parity.bin"
    r500_bin = out_dir / "reader_parity_step0500.bin"
    r080_bin = out_dir / "reader_parity_step0080.bin"
    synth_adapter = out_dir / "synth_adapter_step0500.gguf"
    synth_model = out_dir / "synth_nemochonk_16l.gguf"

    if not args.skip_generate:
        generate_hash_fixture(out_dir, DEFAULT_QWEN_TOK)
        generate_gather_fixture(out_dir)
        generate_reader_fixture(r500_bin, DEFAULT_STEP500_PT)
        generate_reader_fixture(r080_bin, DEFAULT_STEP080_PT)
        build_synthetic_adapter_for_small_table(DEFAULT_STEP500_GGUF, synth_adapter, num_rows=4096)
        build_synthetic_nemochonk_gguf(synth_model, tekken_gguf)

    runs = [
        ("1. hash-parity", [
            str(args.bin), "--mode", "hash-parity",
            "--adapter", str(DEFAULT_STEP500_GGUF),
            "--tekken-vocab", str(tekken_gguf),
            "--fixture", str(hash_bin),
        ]),
        ("2. gather-parity", [
            str(args.bin), "--mode", "gather-parity",
            "--adapter", str(synth_adapter),
            "--fp8-table", str(fp8_path),
            "--gguf-f32", str(gguf_f32_path),
            "--gguf-q51", str(gguf_q51_path),
            "--fixture", str(gather_bin),
        ]),
        ("3a. reader-parity (step0500)", [
            str(args.bin), "--mode", "reader-parity",
            "--adapter", str(DEFAULT_STEP500_GGUF),
            "--fixture", str(r500_bin),
        ]),
        ("3b. reader-parity (step0080)", [
            str(args.bin), "--mode", "reader-parity",
            "--adapter", str(DEFAULT_STEP080_GGUF),
            "--fixture", str(r080_bin),
        ]),
        ("4. prefill-decode-parity", [
            str(args.bin), "--mode", "prefill-decode-parity",
            "--model", str(synth_model),
            "--adapter", str(synth_adapter),
            "--table", str(fp8_path),
            "--tokens", str(tokens_bin),
        ]),
        ("5. zero-scale-parity", [
            str(args.bin), "--mode", "zero-scale-parity",
            "--model", str(synth_model),
            "--adapter", str(synth_adapter),
            "--table", str(fp8_path),
            "--tokens", str(tokens_bin),
        ]),
    ]

    for label, cmd in runs:
        print(f"\n=== {label} ===")
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"FAILED: {label} (exit {rc})")
            return rc

    print("\nALL PARITY CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
