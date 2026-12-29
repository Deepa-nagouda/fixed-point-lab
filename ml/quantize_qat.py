from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from ml.train_fp32 import TinyWaveNet, make_synthetic_waves
from ml.quantize_ptq import quantize_state_dict_int8_per_channel, dequantize_state_dict, state_dict_size_bytes


def fake_quant_per_channel_weight(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    dim0 = w.shape[0]
    flat = w.reshape(dim0, -1)
    scale = (flat.abs().max(dim=1).values.clamp(min=1e-8) / qmax).unsqueeze(1)
    q_ste = (flat / scale).round().clamp(qmin, qmax)
    # Straight-Through Estimator (STE)
    q_out = flat + (q_ste * scale - flat).detach()
    return q_out.reshape(w.shape)


def apply_fake_quant_weights(model: nn.Module):
    for name, p in model.named_parameters():
        if p.ndim >= 2 and "weight" in name:
            p.data = fake_quant_per_channel_weight(p.data, bits=8)


def main():
    ckpt_path = Path("data/tiny_wavenet_fp32.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError("Run `python -m ml.train_fp32` first.")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    X_train, y_train = make_synthetic_waves(2000, length=128, seed=42)
    # Harder noisy validation set so QAT vs PTQ actually separates
    X_noisy, y_noisy = make_synthetic_waves(400, length=128, seed=123)
    X_noisy = X_noisy + 0.45 * torch.randn_like(X_noisy)

    model = TinyWaveNet()
    model.load_state_dict(ckpt["state_dict"])

    model.eval()
    with torch.no_grad():
        fp32_noisy_acc = (model(X_noisy).argmax(dim=1) == y_noisy).float().mean().item()
        q_sd, scales = quantize_state_dict_int8_per_channel(model.state_dict())
        ptq_model = TinyWaveNet()
        ptq_model.load_state_dict(dequantize_state_dict(q_sd, scales))
        ptq_model.eval()
        ptq_noisy_acc = (ptq_model(X_noisy).argmax(dim=1) == y_noisy).float().mean().item()

    loader = DataLoader(TensorDataset(X_train + 0.45 * torch.randn_like(X_train), y_train), batch_size=64, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, 5):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            # Snapshot FP32 weights, forward with fake-quantized weights, update FP32 weights
            fp32_weights = {n: p.data.clone() for n, p in model.named_parameters()}
            for n, p in model.named_parameters():
                if p.ndim >= 2 and "weight" in n:
                    p.data = fake_quant_per_channel_weight(p.data, bits=8)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            for n, p in model.named_parameters():
                p.data = fp32_weights[n]
            opt.step()

    model.eval()
    q_sd_qat, scales_qat = quantize_state_dict_int8_per_channel(model.state_dict())
    qat_model = TinyWaveNet()
    qat_model.load_state_dict(dequantize_state_dict(q_sd_qat, scales_qat))
    qat_model.eval()
    with torch.no_grad():
        qat_noisy_acc = (qat_model(X_noisy).argmax(dim=1) == y_noisy).float().mean().item()

    torch.save(
        {
            "q_state_dict": q_sd_qat,
            "scales": scales_qat,
            "fp32_noisy_acc": fp32_noisy_acc,
            "ptq_noisy_acc": ptq_noisy_acc,
            "qat_noisy_acc": qat_noisy_acc,
        },
        "data/tiny_wavenet_qat_int8.pt",
    )

    print(f"Noisy val acc | FP32: {fp32_noisy_acc:.4f} | PTQ INT8: {ptq_noisy_acc:.4f} | QAT INT8: {qat_noisy_acc:.4f}")
    print(f"QAT INT8 size: {state_dict_size_bytes(q_sd_qat)} bytes")


if __name__ == "__main__":
    main()