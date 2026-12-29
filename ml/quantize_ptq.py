from pathlib import Path
import torch
import torch.nn as nn
from ml.train_fp32 import TinyWaveNet


def state_dict_size_bytes(sd: dict) -> int:
    return sum(v.numel() * v.element_size() for v in sd.values() if torch.is_tensor(v))


def quantize_state_dict_int8_per_channel(sd: dict):
    q_sd = {}
    scales = {}
    for k, v in sd.items():
        if not torch.is_tensor(v) or v.dtype != torch.float32:
            q_sd[k] = v
            continue
        if v.ndim == 0:
            q_sd[k] = v
            continue
        # Per-output-channel symmetric INT8 quantization
        dim0 = v.shape[0]
        flat = v.reshape(dim0, -1)
        max_abs = flat.abs().max(dim=1).values.clamp(min=1e-8)
        scale = max_abs / 127.0
        q = torch.clamp(torch.round(flat / scale.unsqueeze(1)), -128, 127).to(torch.int8)
        q_sd[k] = q.reshape(v.shape)
        scales[k] = scale
    return q_sd, scales


def dequantize_state_dict(q_sd: dict, scales: dict):
    out = {}
    for k, v in q_sd.items():
        if k in scales and torch.is_tensor(v) and v.dtype == torch.int8:
            dim0 = v.shape[0]
            scale = scales[k].unsqueeze(1)
            out[k] = (v.reshape(dim0, -1).to(torch.float32) * scale).reshape(v.shape)
        else:
            out[k] = v
    return out


def main():
    ckpt_path = Path("data/tiny_wavenet_fp32.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError("Run `python -m ml.train_fp32` first.")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    fp32_sd = ckpt["state_dict"]
    X_val = ckpt["X_val"]
    y_val = ckpt["y_val"]

    fp32_model = TinyWaveNet()
    fp32_model.load_state_dict(fp32_sd)
    fp32_model.eval()

    with torch.no_grad():
        fp32_logits = fp32_model(X_val)
        fp32_acc = (fp32_logits.argmax(dim=1) == y_val).float().mean().item()

    q_sd, scales = quantize_state_dict_int8_per_channel(fp32_sd)
    ptq_model = TinyWaveNet()
    ptq_model.load_state_dict(dequantize_state_dict(q_sd, scales))
    ptq_model.eval()

    with torch.no_grad():
        ptq_logits = ptq_model(X_val)
        ptq_acc = (ptq_logits.argmax(dim=1) == y_val).float().mean().item()

    fp32_bytes = state_dict_size_bytes(fp32_sd)
    ptq_bytes = state_dict_size_bytes(q_sd)
    max_logit_err = (fp32_logits - ptq_logits).abs().max().item()

    torch.save(
        {"q_state_dict": q_sd, "scales": scales, "fp32_acc": fp32_acc, "ptq_acc": ptq_acc},
        "data/tiny_wavenet_ptq_int8.pt",
    )

    print(f"FP32 acc: {fp32_acc:.4f} ({fp32_bytes} bytes)")
    print(f"PTQ  acc: {ptq_acc:.4f} ({ptq_bytes} bytes, {fp32_bytes / max(ptq_bytes, 1):.2f}x smaller)")
    print(f"Max abs logit diff: {max_logit_err:.4f}")


if __name__ == "__main__":
    main()