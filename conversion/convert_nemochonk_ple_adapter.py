#!/usr/bin/env python3
"""Convert a NemoChonk Qwen4 PLE reader checkpoint (.pt) into an Avalon GGUF adapter.

Supports both:
  - Production `nemochonk_qwen_ple_v1` checkpoints (`reader_step_XXXX.pt`, `stage2_reader_step_XXXX.pt`)
  - Earlier 80-step smoke-test checkpoints (`transferred_reader_final.pt`) lacking metadata wrappers

Maps NeMo Automodel's 44 logical decoder block indices (`[3, 16]`) to Avalon GGUF's 40 paired block
indices (`[1, 14]`) using NemoChonk's verified `hybrid_layer_pattern`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

import gguf  # noqa: E402

# Verified defaults from inference-engine-handoff.md (used when legacy checkpoints omit metadata)
DEFAULT_HYBRID_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)
DEFAULT_READER_CONFIG = {
    "injection_layers": [3, 16],
    "d_model": 3072,
    "d_mem": 2048,
    "num_streams": 3,
    "num_branches": 4,
    "conv_kernel_size": 4,
}
DEFAULT_PLE_HASH_META = {
    "num_rows": 160_003_584,
    "d_head": 128,
    "ngram_heads": 16,
    "eos_token_id": 248044,
    "layer_multipliers": [23703573157769, 20109073645365, 8052911324071],
    "ngram_heads_vocab_sizes": [
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
    ],
    "ngram_heads_offsets": [
        0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
    ],
}


def build_nemo_to_avalon_map(pattern: str) -> dict[int, int]:
    """Map NeMo Automodel logical layer index (44 blocks) -> Avalon GGUF block index (40 blocks).

    Both representations cover the exact same 72 sub-layers; NeMo keeps `M` and `-` as separate
    blocks while Avalon pairs `M-` into one block. A reader executed *after* NeMo layer `k` must
    run *after* the Avalon block whose final sub-layer matches NeMo layer `k`'s final sub-layer.
    """
    nemo_blocks: list[tuple[int, int]] = []
    i = 0
    while i < len(pattern):
        s, f = pattern[i], pattern[i + 1 : i + 2]
        if s in "M*" and f == "E":
            nemo_blocks.append((i, i + 1))
            i += 2
        elif s in "M-":
            nemo_blocks.append((i, i))
            i += 1
        else:
            raise ValueError(f"Unexpected sub-layer pattern {pattern[i:i+2]!r} at {i}")

    avalon_blocks: list[tuple[int, int]] = []
    i = 0
    while i < len(pattern):
        s, f = pattern[i], pattern[i + 1 : i + 2]
        if s in "M*" and f in "-E":
            avalon_blocks.append((i, i + 1))
            i += 2
        else:
            avalon_blocks.append((i, i))
            i += 1

    end_to_avalon = {sub_end: idx for idx, (_, sub_end) in enumerate(avalon_blocks)}
    mapping: dict[int, int] = {}
    for nemo_idx, (_, sub_end) in enumerate(nemo_blocks):
        if sub_end in end_to_avalon:
            mapping[nemo_idx] = end_to_avalon[sub_end]
    return mapping


def _to_int_list(x: Any) -> list[int]:
    if isinstance(x, torch.Tensor):
        return [int(v) for v in x.detach().cpu().tolist()]
    return [int(v) for v in x]


def _load_ple_weight_scale(ple_meta_path: Path | None, override: float | None) -> float | None:
    if override is not None:
        return float(override)
    if ple_meta_path is None:
        return None
    if ple_meta_path.suffix == ".json":
        data = json.loads(ple_meta_path.read_text(encoding="utf-8"))
        ws = data.get("weight_scale")
        return float(ws) if ws is not None else None
    meta = torch.load(ple_meta_path, map_location="cpu", weights_only=False)
    ws = meta.get("weight_scale")
    if ws is None:
        return None
    if isinstance(ws, torch.Tensor):
        return float(ws.float().mean().item())
    return float(ws)


def _load_qwen_vocab_for_gguf(tok_json_path: Path) -> tuple[list[str], list[int], list[str], int]:
    """Extract tokens, token_type, merges, and eos_token_id from Qwen4 tokenizer.json."""
    q_raw = json.loads(tok_json_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = q_raw["model"]["vocab"]
    added: list[dict[str, Any]] = q_raw.get("added_tokens", [])

    max_id = max(
        [max(vocab.values())] + ([int(a["id"]) for a in added] if added else [0])
    )
    n_tokens = max_id + 1
    tokens = [""] * n_tokens
    # gguf.TokenType: NORMAL=1, CONTROL=3, USER_DEFINED=4
    token_types = [1] * n_tokens

    for tok_str, tid in vocab.items():
        idx = int(tid)
        tokens[idx] = tok_str
        token_types[idx] = 1  # NORMAL

    eos_id = 248044
    for a in added:
        idx = int(a["id"])
        content = str(a["content"])
        tokens[idx] = content
        token_types[idx] = 3 if bool(a.get("special", False)) else 4
        if content == "<|endoftext|>":
            eos_id = idx

    raw_merges = q_raw["model"]["merges"]
    merges: list[str] = []
    for m in raw_merges:
        if isinstance(m, str):
            merges.append(m)
        elif isinstance(m, (list, tuple)) and len(m) == 2:
            merges.append(f"{m[0]} {m[1]}")
        else:
            raise ValueError(f"Unexpected merge entry: {m!r}")

    return tokens, token_types, merges, eos_id


def _bf16_tensor_to_u16_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy()


def _f32_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()


def convert_checkpoint(
    ckpt_path: Path,
    qwen_tok_path: Path,
    out_path: Path,
    *,
    ple_meta_path: Path | None = None,
    ple_weight_scale: float | None = None,
    injection_layers_override: list[int] | None = None,
    already_avalon_layers: bool = False,
    tekken_special_offset: int = 1000,
    rms_eps: float = 1e-6,
    conv_residual_scale: float = 0.25,
) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "readers_state_dict" not in ckpt:
        raise ValueError(f"Unsupported checkpoint structure in {ckpt_path}")

    sd: dict[str, torch.Tensor] = ckpt["readers_state_dict"]
    fmt = str(ckpt.get("format_version", "nemochonk_qwen_ple_v1"))
    is_legacy = "reader_config" not in ckpt or "ple_hash_meta" not in ckpt

    cfg = dict(DEFAULT_READER_CONFIG)
    if "reader_config" in ckpt:
        cfg.update(ckpt["reader_config"])

    hash_meta = dict(DEFAULT_PLE_HASH_META)
    if "ple_hash_meta" in ckpt:
        hash_meta.update(ckpt["ple_hash_meta"])

    nemo_layers = (
        list(injection_layers_override)
        if injection_layers_override is not None
        else _to_int_list(cfg["injection_layers"])
    )
    if already_avalon_layers:
        avalon_layers = list(nemo_layers)
    else:
        n2a = build_nemo_to_avalon_map(DEFAULT_HYBRID_PATTERN)
        avalon_layers = []
        for nl in nemo_layers:
            if nl not in n2a:
                raise ValueError(
                    f"NeMo layer {nl} does not end on an Avalon block boundary! "
                    f"Valid indices: {sorted(n2a.keys())}"
                )
            avalon_layers.append(n2a[nl])

    d_model = int(cfg["d_model"])
    d_mem = int(cfg["d_mem"])
    num_streams = int(cfg["num_streams"])
    num_branches = int(cfg["num_branches"])
    conv_k = int(cfg["conv_kernel_size"])

    num_rows = int(hash_meta["num_rows"])
    d_head = int(hash_meta["d_head"])
    ngram_heads = int(hash_meta["ngram_heads"])
    eos_token_id = int(hash_meta["eos_token_id"])
    multipliers = _to_int_list(hash_meta["layer_multipliers"])
    vocab_sizes = _to_int_list(hash_meta["ngram_heads_vocab_sizes"])
    offsets = _to_int_list(hash_meta["ngram_heads_offsets"])

    assert len(multipliers) == 3, f"Expected 3 multipliers, got {len(multipliers)}"
    assert len(vocab_sizes) == ngram_heads
    assert len(offsets) == ngram_heads
    assert d_head * ngram_heads == d_mem, f"{d_head} * {ngram_heads} != {d_mem}"

    weight_scale = _load_ple_weight_scale(ple_meta_path, ple_weight_scale)

    tokens, token_types, merges, tok_eos = _load_qwen_vocab_for_gguf(qwen_tok_path)
    if eos_token_id != tok_eos:
        print(
            f"[convert] Warning: checkpoint eos_token_id={eos_token_id} != tokenizer eos={tok_eos}; "
            f"keeping checkpoint eos_token_id={eos_token_id}."
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out_path), arch="nemochonk")

    # Core adapter metadata
    writer.add_string("general.type", "adapter")
    writer.add_string("adapter.type", "nemochonk_ple")
    writer.add_string("adapter.format_version", fmt)
    if "target_model" in ckpt:
        writer.add_string("nemochonk_ple.target_model", str(ckpt["target_model"]))
    if "donor_ple_repo" in ckpt:
        writer.add_string("nemochonk_ple.donor_ple_repo", str(ckpt["donor_ple_repo"]))
    if "step" in ckpt:
        writer.add_uint32("nemochonk_ple.step", int(ckpt["step"]))
    if "tokens_seen" in ckpt:
        writer.add_uint64("nemochonk_ple.tokens_seen", int(ckpt["tokens_seen"]))

    # Reader geometry & layer mapping
    writer.add_key_value("nemochonk_ple.injection_layers", [int(x) for x in avalon_layers], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
    writer.add_key_value("nemochonk_ple.nemo_injection_layers", [int(x) for x in nemo_layers], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
    writer.add_uint32("nemochonk_ple.d_model", d_model)
    writer.add_uint32("nemochonk_ple.d_mem", d_mem)
    writer.add_uint32("nemochonk_ple.num_streams", num_streams)
    writer.add_uint32("nemochonk_ple.num_branches", num_branches)
    writer.add_uint32("nemochonk_ple.conv_kernel_size", conv_k)
    writer.add_float32("nemochonk_ple.rms_eps", float(rms_eps))
    writer.add_float32("nemochonk_ple.conv_residual_scale", float(conv_residual_scale))
    mask_special_tokens = bool(cfg.get("mask_special_tokens", False))
    special_thresh = int(cfg.get("special_token_id_threshold", tekken_special_offset))
    writer.add_uint32("nemochonk_ple.tekken_special_offset", special_thresh)
    writer.add_bool("nemochonk_ple.mask_special_tokens", mask_special_tokens)

    # Hash metadata (explicit uint64 arrays to preserve full 64-bit multipliers!)
    writer.add_uint64("nemochonk_ple.ple_num_rows", num_rows)
    writer.add_uint32("nemochonk_ple.ple_head_dim", d_head)
    writer.add_uint32("nemochonk_ple.ple_ngram_heads", ngram_heads)
    writer.add_uint32("nemochonk_ple.ple_eos_token_id", eos_token_id)
    writer.add_key_value("nemochonk_ple.ple_layer_multipliers", [int(x) for x in multipliers], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
    writer.add_key_value("nemochonk_ple.ple_head_vocab_sizes", [int(x) for x in vocab_sizes], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
    writer.add_key_value("nemochonk_ple.ple_head_offsets", [int(x) for x in offsets], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
    if weight_scale is not None:
        writer.add_float32("nemochonk_ple.ple_weight_scale", weight_scale)

    # Embedded Qwen4 BPE tokenizer (pre="qwen35" -> exact regex + BPE merges without ignore_merges)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen35")
    writer.add_token_list(tokens)
    writer.add_token_types(token_types)
    writer.add_token_merges(merges)
    writer.add_eos_token_id(eos_token_id)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    # Pack per-site tensors
    total_params = 0
    for s, nemo_l in enumerate(nemo_layers):
        prefix = f"layer_{nemo_l}."
        w_v = sd[f"{prefix}w_v.weight"]
        w_ks = [sd[f"{prefix}w_k.{r}.weight"] for r in range(num_branches)]
        assert w_v.shape == (d_model, d_mem), f"{prefix}w_v.weight shape {tuple(w_v.shape)}"
        for r, wk in enumerate(w_ks):
            assert wk.shape == (d_model, d_mem), f"{prefix}w_k.{r}.weight shape {tuple(wk.shape)}"

        w_vk = torch.cat([w_v] + w_ks, dim=0)  # [(1 + R) * d_model, d_mem] -> GGML ne=[d_mem, (1+R)*d_model]
        ple_conv = sd[f"{prefix}ple_conv.weight"].reshape(d_mem, conv_k)  # GGML ne=[conv_k, d_mem]
        ple_conv_norm = sd[f"{prefix}ple_conv_norm.weight"].reshape(d_mem)
        stream_read_logit = sd[f"{prefix}stream_read_logit"].reshape(num_streams)
        norm_h = sd[f"{prefix}norm_h.weight"].reshape(d_model)
        norm_k = torch.stack(
            [sd[f"{prefix}norm_k.{r}.weight"].reshape(d_model) for r in range(num_branches)],
            dim=0,
        )  # [R, d_model] -> GGML ne=[d_model, R]
        gate_bias = sd[f"{prefix}gate_bias"].reshape(num_branches, 1)  # GGML ne=[1, R]
        stream_write_scale = sd[f"{prefix}stream_write_scale"].reshape(num_streams, 1)  # GGML ne=[1, S]

        writer.add_tensor(
            f"ple_reader.{s}.w_vk",
            _bf16_tensor_to_u16_np(w_vk),
            raw_dtype=gguf.GGMLQuantizationType.BF16,
        )
        writer.add_tensor(f"ple_reader.{s}.ple_conv", _f32_np(ple_conv))
        writer.add_tensor(f"ple_reader.{s}.ple_conv_norm", _f32_np(ple_conv_norm))
        writer.add_tensor(f"ple_reader.{s}.stream_read_logit", _f32_np(stream_read_logit))
        writer.add_tensor(f"ple_reader.{s}.norm_h", _f32_np(norm_h))
        writer.add_tensor(f"ple_reader.{s}.norm_k", _f32_np(norm_k))
        writer.add_tensor(f"ple_reader.{s}.gate_bias", _f32_np(gate_bias))
        writer.add_tensor(f"ple_reader.{s}.stream_write_scale", _f32_np(stream_write_scale))

        site_params = sum(
            t.numel()
            for t in (w_vk, ple_conv, ple_conv_norm, stream_read_logit, norm_h, norm_k, gate_bias, stream_write_scale)
        )
        total_params += site_params

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mib = out_path.stat().st_size / (1024 * 1024)
    print(
        f"[convert] Wrote {out_path} ({size_mib:.2f} MiB) | fmt={fmt} legacy_defaults={is_legacy} | "
        f"nemo_layers={nemo_layers} -> avalon_layers={avalon_layers} | "
        f"params={total_params:,} | qwen_vocab={len(tokens):,} merges={len(merges):,} | "
        f"mask_special={mask_special_tokens} thresh={special_thresh} | "
        f"weight_scale={weight_scale}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Convert NemoChonk Qwen4 PLE checkpoint (.pt) to Avalon GGUF adapter")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to reader_step_XXXX.pt or transferred_reader_final.pt")
    p.add_argument("--qwen-tokenizer", type=Path, required=True, help="Path to qwen4_tokenizer.json")
    p.add_argument("--out", type=Path, required=True, help="Output .gguf adapter path")
    p.add_argument("--ple-meta", type=Path, default=None, help="Optional ple_meta.pt or JSON to embed weight_scale")
    p.add_argument("--ple-weight-scale", type=float, default=None, help="Explicit float32 FP8 weight_scale override")
    p.add_argument("--injection-layers", type=int, nargs="+", default=None, help="Override injection layer indices")
    p.add_argument("--already-avalon-layers", action="store_true", help="Do not map NeMo 44-block indices to Avalon 40-block indices")
    args = p.parse_args()

    convert_checkpoint(
        args.checkpoint,
        args.qwen_tokenizer,
        args.out,
        ple_meta_path=args.ple_meta,
        ple_weight_scale=args.ple_weight_scale,
        injection_layers_override=args.injection_layers,
        already_avalon_layers=args.already_avalon_layers,
    )


if __name__ == "__main__":
    main()
