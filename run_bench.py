import csv
import time
from pathlib import Path
import numpy as np
import torch
from ml.train_fp32 import TinyWaveNet
from ml.quantize_ptq import dequantize_state_dict, state_dict_size_bytes


def count_macs_tiny_wavenet(length: int = 128) -> int:
    # Conv1d(1->16, k=5, L=128) + Conv1d(16->32, k=5, L=64) + Linear(32->4)
    conv1_macs = 1 * 16 * 5 * length
    conv2_macs = 16 * 32 * 5 * (length // 2)
    fc_macs = 32 * 4
    return conv1_macs + conv2_macs + fc_macs


def measure_latency_ms(model: torch.nn.Module, x: torch.Tensor, runs: int = 200, warmup: int = 20):
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        times_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(x)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 99))


def main():
    fp32_ckpt = torch.load("data/tiny_wavenet_fp32.pt", map_location="cpu")
    ptq_ckpt = torch.load("data/tiny_wavenet_ptq_int8.pt", map_location="cpu")
    qat_ckpt = torch.load("data/tiny_wavenet_qat_int8.pt", map_location="cpu")

    X_val = fp32_ckpt["X_val"]
    y_val = fp32_ckpt["y_val"]
    x_single = X_val[:1]
    macs = count_macs_tiny_wavenet(X_val.shape[-1])

    fp32_model = TinyWaveNet()
    fp32_model.load_state_dict(fp32_ckpt["state_dict"])
    fp32_model.eval()

    ptq_model = TinyWaveNet()
    ptq_model.load_state_dict(dequantize_state_dict(ptq_ckpt["q_state_dict"], ptq_ckpt["scales"]))
    ptq_model.eval()

    qat_model = TinyWaveNet()
    qat_model.load_state_dict(dequantize_state_dict(qat_ckpt["q_state_dict"], qat_ckpt["scales"]))
    qat_model.eval()

    with torch.no_grad():
        ref_logits = fp32_model(X_val)
        ptq_logits = ptq_model(X_val)
        qat_logits = qat_model(X_val)

    rows = []
    for name, model, logits, size_bytes in [
        ("FP32", fp32_model, ref_logits, state_dict_size_bytes(fp32_ckpt["state_dict"])),
        ("PTQ_INT8", ptq_model, ptq_logits, state_dict_size_bytes(ptq_ckpt["q_state_dict"])),
        ("QAT_INT8", qat_model, qat_logits, state_dict_size_bytes(qat_ckpt["q_state_dict"])),
    ]:
        acc = (logits.argmax(dim=1) == y_val).float().mean().item()
        max_err = (logits - ref_logits).abs().max().item()
        p50, p99 = measure_latency_ms(model, x_single)
        rows.append({
            "variant": name,
            "size_bytes": size_bytes,
            "macs": macs,
            "val_acc": round(acc, 4),
            "max_logit_err": round(max_err, 6),
            "p50_ms": round(p50, 4),
            "p99_ms": round(p99, 4),
        })

    Path("results").mkdir(exist_ok=True)
    csv_path = Path("results/bench.csv")
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'Variant':<10} {'Bytes':>8} {'MACs':>8} {'Acc':>7} {'MaxErr':>10} {'p50(ms)':>9} {'p99(ms)':>9}")
    for r in rows:
        print(f"{r['variant']:<10} {r['size_bytes']:>8} {r['macs']:>8} {r['val_acc']:>7.4f} {r['max_logit_err']:>10.6f} {r['p50_ms']:>9.4f} {r['p99_ms']:>9.4f}")
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()