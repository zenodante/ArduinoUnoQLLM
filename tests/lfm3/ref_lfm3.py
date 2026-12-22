#!/usr/bin/env python3
"""Independent Python/NumPy FP32 reference for LFM3-1.7B GGUF (M1 verification).

Directly decodes Q4_0, Q4_K, Q6_K, and F32 tensors from GGUF without llama.cpp/ggml,
implements the exact 24-layer LFM3 hybrid forward pass (13 ShortConv + 6 Global Attn + 5 Sliding Attn)
matching LiquidAI/LFM3-1.7B modeling_lfm3.py, and saves layer checkpoints for C++ verification.
"""
import argparse
import math
import os
import struct
from pathlib import Path
import numpy as np


def read_gguf(path: str):
    f = open(path, "rb")
    magic = f.read(4)
    assert magic == b"GGUF", f"Bad magic: {magic}"
    ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
    assert ver == 3

    def read_str():
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")

    def read_val(vt):
        if vt in (0, 1, 7):
            return struct.unpack("<B" if vt != 1 else "<b", f.read(1))[0]
        if vt in (2, 3):
            return struct.unpack("<H" if vt == 2 else "<h", f.read(2))[0]
        if vt in (4, 5, 6):
            return struct.unpack("<I" if vt == 4 else ("<i" if vt == 5 else "<f"), f.read(4))[0]
        if vt in (10, 11, 12):
            return struct.unpack("<Q" if vt == 10 else ("<q" if vt == 11 else "<d"), f.read(8))[0]
        if vt == 8:
            return read_str()
        if vt == 9:
            at, an = struct.unpack("<IQ", f.read(12))
            if an <= 64:
                return [read_val(at) for _ in range(an)]
            if at == 8:
                for _ in range(an):
                    read_str()
            elif at in (0, 1, 7):
                f.seek(an, 1)
            elif at in (2, 3):
                f.seek(an * 2, 1)
            elif at in (4, 5, 6):
                f.seek(an * 4, 1)
            elif at in (10, 11, 12):
                f.seek(an * 8, 1)
            else:
                for _ in range(an):
                    read_val(at)
            return None
        raise ValueError(f"Unsupported vt={vt}")

    meta = {}
    for _ in range(n_kv):
        k = read_str()
        (vt,) = struct.unpack("<I", f.read(4))
        meta[k] = read_val(vt)

    tensors = {}
    for _ in range(n_tensors):
        name = read_str()
        (nd,) = struct.unpack("<I", f.read(4))
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        tt, off = struct.unpack("<IQ", f.read(12))
        tensors[name] = (tt, dims, off)

    align = meta.get("general.alignment", 32)
    data_offset = (f.tell() + align - 1) // align * align
    return f, meta, tensors, data_offset


def dequant_q4_0(raw: bytes, n_rows: int, n_cols: int) -> np.ndarray:
    nb = n_cols // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, nb, 18)
    d = arr[:, :, :2].copy().view(np.float16).astype(np.float32)  # [R, nb, 1]
    qs = arr[:, :, 2:]  # [R, nb, 16]
    lo = (qs & 0x0F).astype(np.int16) - 8
    hi = (qs >> 4).astype(np.int16) - 8
    q = np.concatenate([lo, hi], axis=-1).astype(np.float32)  # [R, nb, 32]
    return (q * d).reshape(n_rows, n_cols)


def dequant_q4_k(raw: bytes, n_rows: int, n_cols: int) -> np.ndarray:
    nb = n_cols // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, nb, 144)
    d = arr[:, :, 0:2].copy().view(np.float16).astype(np.float32)      # [R, nb, 1]
    dmin = arr[:, :, 2:4].copy().view(np.float16).astype(np.float32)   # [R, nb, 1]
    sc_bytes = arr[:, :, 4:16]   # [R, nb, 12]
    qs = arr[:, :, 16:144]       # [R, nb, 128]

    out = np.empty((n_rows, nb, 256), dtype=np.float32)
    for j in range(4):
        sc0 = (sc_bytes[:, :, j] & 63).astype(np.float32)
        m0 = (sc_bytes[:, :, j + 4] & 63).astype(np.float32)
        sc1 = ((sc_bytes[:, :, j + 4] & 0x0F) | ((sc_bytes[:, :, j] >> 6) << 4)).astype(np.float32)
        m1 = ((sc_bytes[:, :, j + 4] >> 4) | ((sc_bytes[:, :, j + 4] >> 6) << 4)).astype(np.float32)
        # Wait: exact get_scale_min_k4 for j=4..7 uses scales[j+4] and scales[j-4], scales[j]!
        # Let's compute sc[0..7] and m[0..7] directly by exact index:
    scs = np.empty((n_rows, nb, 8), dtype=np.float32)
    mns = np.empty((n_rows, nb, 8), dtype=np.float32)
    for j in range(4):
        scs[:, :, j] = sc_bytes[:, :, j] & 63
        mns[:, :, j] = sc_bytes[:, :, j + 4] & 63
    for j in range(4, 8):
        scs[:, :, j] = (sc_bytes[:, :, j + 4] & 0x0F) | ((sc_bytes[:, :, j - 4] >> 6) << 4)
        mns[:, :, j] = (sc_bytes[:, :, j + 4] >> 4) | ((sc_bytes[:, :, j] >> 6) << 4)

    for chunk in range(4):
        q = qs[:, :, chunk * 32 : (chunk + 1) * 32]
        d1 = (d[:, :, 0] * scs[:, :, 2 * chunk])[:, :, None]
        min1 = (dmin[:, :, 0] * mns[:, :, 2 * chunk])[:, :, None]
        d2 = (d[:, :, 0] * scs[:, :, 2 * chunk + 1])[:, :, None]
        min2 = (dmin[:, :, 0] * mns[:, :, 2 * chunk + 1])[:, :, None]
        out[:, :, chunk * 64 : chunk * 64 + 32] = d1 * (q & 0x0F).astype(np.float32) - min1
        out[:, :, chunk * 64 + 32 : chunk * 64 + 64] = d2 * (q >> 4).astype(np.float32) - min2
    return out.reshape(n_rows, n_cols)


def dequant_q6_k(raw: bytes, n_rows: int, n_cols: int) -> np.ndarray:
    nb = n_cols // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, nb, 210)
    ql = arr[:, :, 0:128]
    qh = arr[:, :, 128:192]
    sc = arr[:, :, 192:208].view(np.int8).astype(np.float32)  # [R, nb, 16]
    d = arr[:, :, 208:210].copy().view(np.float16).astype(np.float32)  # [R, nb, 1]

    out = np.empty((n_rows, nb, 256), dtype=np.float32)
    for h in range(2):
        ql_h = ql[:, :, h * 64 : (h + 1) * 64]
        qh_h = qh[:, :, h * 32 : (h + 1) * 32]
        for c in range(4):
            lo = (ql_h[:, :, (c & 1) * 32 : (c & 1) * 32 + 32] >> (4 * (c >> 1))) & 0x0F
            hi = (qh_h >> (2 * c)) & 0x03
            q = (lo.astype(np.int16) + 16 * hi.astype(np.int16) - 32).astype(np.float32)
            base_j = h * 128 + c * 32
            sb0 = base_j // 16
            sb1 = sb0 + 1
            out[:, :, base_j : base_j + 16] = d * sc[:, :, sb0 : sb0 + 1] * q[:, :, :16]
            out[:, :, base_j + 16 : base_j + 32] = d * sc[:, :, sb1 : sb1 + 1] * q[:, :, 16:]
    return out.reshape(n_rows, n_cols)


def load_tensor_f32(f, tensors, data_offset, name: str) -> np.ndarray:
    tt, dims, off = tensors[name]
    f.seek(data_offset + off)
    if len(dims) == 1:
        n_rows, n_cols = 1, dims[0]
    else:
        n_cols, n_rows = dims[0], int(np.prod(dims[1:]))
    if tt == 0:
        arr = np.frombuffer(f.read(n_rows * n_cols * 4), dtype=np.float32).copy()
        return arr.reshape(dims[0]) if len(dims) == 1 else arr.reshape(n_rows, n_cols)
    elif tt == 2:
        raw = f.read(n_rows * (n_cols // 32) * 18)
        return dequant_q4_0(raw, n_rows, n_cols)
    elif tt == 12:
        raw = f.read(n_rows * (n_cols // 256) * 144)
        return dequant_q4_k(raw, n_rows, n_cols)
    elif tt == 14:
        raw = f.read(n_rows * (n_cols // 256) * 210)
        return dequant_q6_k(raw, n_rows, n_cols)
    raise ValueError(f"Unsupported tensor type {tt} for {name}")


def load_embd_rows(f, tensors, data_offset, token_ids) -> np.ndarray:
    tt, dims, off = tensors["token_embd.weight"]
    n_cols = dims[0]
    row_bytes = (n_cols // 256) * 210 if tt == 14 else ((n_cols // 32) * 18 if tt == 2 else (n_cols // 256) * 144)
    out = np.empty((len(token_ids), n_cols), dtype=np.float32)
    for i, tid in enumerate(token_ids):
        f.seek(data_offset + off + int(tid) * row_bytes)
        raw = f.read(row_bytes)
        if tt == 14:
            out[i] = dequant_q6_k(raw, 1, n_cols)[0]
        elif tt == 2:
            out[i] = dequant_q4_0(raw, 1, n_cols)[0]
        elif tt == 12:
            out[i] = dequant_q4_k(raw, 1, n_cols)[0]
    return out


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    var = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)) * w


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def apply_rope(vec: np.ndarray, pos_ids: np.ndarray, base: float, rot_pairs: int) -> np.ndarray:
    # vec: [T, H, 128]
    out = vec.copy()
    head_dim = vec.shape[-1]
    half = head_dim // 2
    idx = np.arange(rot_pairs, dtype=np.float64)
    inv_freq = 1.0 / (base ** (2.0 * idx / head_dim))  # [rot_pairs]
    angles = pos_ids[:, None].astype(np.float64) * inv_freq[None, :]  # [T, rot_pairs]
    cos = np.cos(angles).astype(np.float32)[:, None, :]
    sin = np.sin(angles).astype(np.float32)[:, None, :]
    x1 = vec[:, :, :rot_pairs]
    x2 = vec[:, :, half : half + rot_pairs]
    out[:, :, :rot_pairs] = x1 * cos - x2 * sin
    out[:, :, half : half + rot_pairs] = x2 * cos + x1 * sin
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ids", default="124894,124899,5922,207,11253,5899,697,5700,55,1392,8167,124900,207,124899,63514,207,124901,124902")
    ap.add_argument("--max-layers", type=int, default=24)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    token_ids = [int(x) for x in args.ids.split(",")]
    T = len(token_ids)
    pos_ids = np.arange(T, dtype=np.int64)

    f, meta, tensors, data_offset = read_gguf(args.model)
    eps = float(meta["lfm3.attention.layer_norm_rms_epsilon"])
    kv_heads_arr = meta["lfm3.attention.head_count_kv"]
    swa_pat = meta["lfm3.attention.sliding_window_pattern"]
    swa_win = int(meta["lfm3.attention.sliding_window"])
    base_global = float(meta["lfm3.rope.freq_base"])
    base_swa = float(meta["lfm3.rope.freq_base_swa"])

    x = load_embd_rows(f, tensors, data_offset, token_ids)  # [T, 2048]
    x[-1].astype(np.float32).tofile(out_dir / "embed_last.f32")

    for l in range(args.max_layers):
        p = f"blk.{l}."
        attn_norm_w = load_tensor_f32(f, tensors, data_offset, p + "attn_norm.weight")
        post_attn_w = load_tensor_f32(f, tensors, data_offset, p + "post_attention_norm.weight")
        ffn_norm_w = load_tensor_f32(f, tensors, data_offset, p + "ffn_norm.weight")
        post_ffn_w = load_tensor_f32(f, tensors, data_offset, p + "post_ffw_norm.weight")

        u = rms_norm(x, attn_norm_w, eps)
        if kv_heads_arr[l] == 0:
            # ShortConv
            w_in = load_tensor_f32(f, tensors, data_offset, p + "shortconv.in_proj.weight")  # [6144, 2048]
            w_conv = load_tensor_f32(f, tensors, data_offset, p + "shortconv.conv.weight")   # [2048, 7]
            w_out = load_tensor_f32(f, tensors, data_offset, p + "shortconv.out_proj.weight")  # [2048, 2048]
            bcx = u @ w_in.T  # [T, 6144]
            B = bcx[:, 0:2048]
            C = bcx[:, 2048:4096]
            X = bcx[:, 4096:6144]
            a = B * X  # [T, 2048]
            # 7-tap causal depthwise conv: s[t] = sum_{j=0..6} w_conv[:, j] * a[t - 6 + j]
            a_pad = np.zeros((T + 6, 2048), dtype=np.float32)
            a_pad[6:, :] = a
            s = np.zeros((T, 2048), dtype=np.float32)
            for j in range(7):
                s += a_pad[j : j + T, :] * w_conv[:, j][None, :]
            op_out = (C * s) @ w_out.T
            if l in (0, 23):
                bcx[-1].astype(np.float32).tofile(out_dir / f"l{l}_bcx_last.f32")
                s[-1].astype(np.float32).tofile(out_dir / f"l{l}_conv_s_last.f32")
                op_out[-1].astype(np.float32).tofile(out_dir / f"l{l}_op_last.f32")
        else:
            is_swa = (swa_pat[l] != 0)
            w_q = load_tensor_f32(f, tensors, data_offset, p + "attn_q.weight")       # [2048, 2048]
            w_k = load_tensor_f32(f, tensors, data_offset, p + "attn_k.weight")       # [512, 2048]
            w_v = load_tensor_f32(f, tensors, data_offset, p + "attn_v.weight")       # [512, 2048]
            w_o = load_tensor_f32(f, tensors, data_offset, p + "attn_output.weight")  # [2048, 2048]
            w_g = load_tensor_f32(f, tensors, data_offset, p + "attn_gate.weight")    # [16, 2048]
            qn_w = load_tensor_f32(f, tensors, data_offset, p + "attn_q_norm.weight") # [128]
            kn_w = load_tensor_f32(f, tensors, data_offset, p + "attn_k_norm.weight") # [128]

            q = rms_norm((u @ w_q.T).reshape(T, 16, 128), qn_w, eps)
            k = rms_norm((u @ w_k.T).reshape(T, 4, 128), kn_w, eps)
            v = (u @ w_v.T).reshape(T, 4, 128)

            if l in (2, 4):
                q[-1].astype(np.float32).tofile(out_dir / f"l{l}_q_prerope_last.f32")
                k[-1].astype(np.float32).tofile(out_dir / f"l{l}_k_prerope_last.f32")

            if is_swa:
                q = apply_rope(q, pos_ids, base_swa, 64)
                k = apply_rope(k, pos_ids, base_swa, 64)
            else:
                q = apply_rope(q, pos_ids, base_global, 32)
                k = apply_rope(k, pos_ids, base_global, 32)

            if l in (2, 4):
                q[-1].astype(np.float32).tofile(out_dir / f"l{l}_q_postrope_last.f32")
                k[-1].astype(np.float32).tofile(out_dir / f"l{l}_k_postrope_last.f32")

            scale = 1.0 / math.sqrt(128.0)
            attn_out = np.zeros((T, 16, 128), dtype=np.float32)
            for h in range(16):
                kvh = h // 4
                scores = (q[:, h, :] @ k[:, kvh, :].T) * scale  # [T, T]
                for t in range(T):
                    lo = max(0, t - (swa_win - 1)) if is_swa else 0
                    row_s = scores[t, lo : t + 1]
                    mx = np.max(row_s)
                    ex = np.exp(row_s - mx)
                    probs = ex / np.sum(ex)
                    attn_out[t, h, :] = probs @ v[lo : t + 1, kvh, :]

            gate = sigmoid(u @ w_g.T)  # [T, 16]
            attn_out = (attn_out * gate[:, :, None]).reshape(T, 2048)
            op_out = attn_out @ w_o.T
            if l in (2, 4):
                gate[-1].astype(np.float32).tofile(out_dir / f"l{l}_gate_last.f32")
                op_out[-1].astype(np.float32).tofile(out_dir / f"l{l}_op_last.f32")

        r = x + rms_norm(op_out, post_attn_w, eps)

        v_ffn = rms_norm(r, ffn_norm_w, eps)
        w_gate = load_tensor_f32(f, tensors, data_offset, p + "ffn_gate.weight")
        w_up = load_tensor_f32(f, tensors, data_offset, p + "ffn_up.weight")
        w_down = load_tensor_f32(f, tensors, data_offset, p + "ffn_down.weight")
        z = (silu(v_ffn @ w_gate.T) * (v_ffn @ w_up.T)) @ w_down.T
        x = r + rms_norm(z, post_ffn_w, eps)

        x[-1].astype(np.float32).tofile(out_dir / f"l{l}_out_last.f32")
        if l in (0, 2, 4, 23):
            print(f"layer {l:2d} ({'conv' if kv_heads_arr[l]==0 else ('swa' if swa_pat[l] else 'full'):4s}): "
                  f"out_last L2={np.linalg.norm(x[-1]):.6f} mean={np.mean(x[-1]):.6f}")

    if args.max_layers == 24:
        out_norm_w = load_tensor_f32(f, tensors, data_offset, "output_norm.weight")
        h_last = rms_norm(x[-1], out_norm_w, eps)
        h_last.astype(np.float32).tofile(out_dir / "final_norm_last.f32")

        # Tied LM head: stream token_embd.weight in chunks of 4096 rows to keep RAM low
        tt, dims, off = tensors["token_embd.weight"]
        V, K = dims[1], dims[0]
        row_bytes = (K // 256) * 210
        logits = np.empty(V, dtype=np.float32)
        chunk = 4096
        f.seek(data_offset + off)
        for r0 in range(0, V, chunk):
            nr = min(chunk, V - r0)
            w_chunk = dequant_q6_k(f.read(nr * row_bytes), nr, K)
            logits[r0 : r0 + nr] = w_chunk @ h_last
        logits.astype(np.float32).tofile(out_dir / "logits_last.f32")
        top5 = np.argsort(logits)[::-1][:5]
        print("Top-5 next token IDs:", [(int(i), float(logits[i])) for i in top5])
    f.close()


if __name__ == "__main__":
    main()
