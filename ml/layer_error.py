import csv
from pathlib import Path
import torch
import torch.nn as nn
from ml.train_fp32 import TinyWaveNet
from ml.quantize_ptq import dequantize_state_dict


def collect_activations(model: nn.Module, x: torch.Tensor) -> dict[str, torch.Tensor]:
    acts: dict[str, torch.Tensor] = {}
    hooks = []

    for idx, layer in enumerate(model.net):
        name = f"{idx:02d}_{layer.__class__.__name__}"

        def make_hook(layer_name: str):
            def _hook(_module, _inp, out):
                acts[layer_name] = out.detach().cpu()
            return _hook

        hooks.append(layer.register_forward_hook(make_hook(name)))

    model.eval()
    with torch.no_grad():
        model(x)

    for h in hooks:
        h.remove()

    return acts


def rel_l2_and_max(ref: torch.Tensor, test: torch.Tensor) -> tuple[float, float]:
    diff = ref - test
    denom = torch.linalg.norm(ref).item()
    rel_l2 = torch.linalg.norm(diff).item() / max(denom, 1e-12)
    max_err = diff.abs().max().item()
    return rel_l2, max_err


def main():
    fp32_ckpt = torch.load("data/tiny_wavenet_fp32.pt", map_location="cpu")
    ptq_ckpt = torch.load("data/tiny_wavenet_ptq_int8.pt", map_location="cpu")
    qat_ckpt = torch.load("data/tiny_wavenet_qat_int8.pt", map_location="cpu")

    x_val = fp32_ckpt["X_val"]

    fp32_model = TinyWaveNet()
    fp32_model.load_state_dict(fp32_ckpt["state_dict"])

    ptq_model = TinyWaveNet()
    ptq_model.load_state_dict(dequantize_state_dict(ptq_ckpt["q_state_dict"], ptq_ckpt["scales"]))

    qat_model = TinyWaveNet()
    qat_model.load_state_dict(dequantize_state_dict(qat_ckpt["q_state_dict"], qat_ckpt["scales"]))

    fp32_acts = collect_activations(fp32_model, x_val)
    ptq_acts = collect_activations(ptq_model, x_val)
    qat_acts = collect_activations(qat_model, x_val)

    rows = []
    for layer_name in fp32_acts:
        ptq_l2, ptq_max = rel_l2_and_max(fp32_acts[layer_name], ptq_acts[layer_name])
        qat_l2, qat_max = rel_l2_and_max(fp32_acts[layer_name], qat_acts[layer_name])
        rows.append({
            "layer": layer_name,
            "ptq_rel_l2": round(ptq_l2, 6),
            "ptq_max_err": round(ptq_max, 6),
            "qat_rel_l2": round(qat_l2, 6),
            "qat_max_err": round(qat_max, 6),
        })

    Path("results").mkdir(exist_ok=True)
    out_csv = Path("results/layer_error.csv")
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'Layer':<24} {'PTQ_L2':>10} {'PTQ_Max':>10} {'QAT_L2':>10} {'QAT_Max':>10}")
    for r in rows:
        print(f"{r['layer']:<24} {r['ptq_rel_l2']:>10.6f} {r['ptq_max_err']:>10.6f} {r['qat_rel_l2']:>10.6f} {r['qat_max_err']:>10.6f}")
    print(f"Saved {out_csv}")


if __name__ == "__main__":
    main()