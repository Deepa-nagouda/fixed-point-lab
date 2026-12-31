# Fixed-Point and Benchmark Lab

Reusable embedded DSP and INT8 quantization benchmark harness built in Python, C, and CMSIS-DSP.

## Highlights
- **Q15 FIR overflow verification:** Saturating accumulation avoids wrap-around distortion spikes (~30.2 dB SQNR gain over naive wrap-around).
- **Model compression (`TinyWaveNet`):** 2,820 parameters, 174,208 MACs; per-channel INT8 reduces weights from **11,280 B to 2,820 B (4.00x)**.
- **Accuracy & latency:** Noisy-validation accuracy stays at **1.0000** across FP32, PTQ INT8, and QAT INT8, with `p50` CPU latency dropping from `0.1119 ms` (FP32) to `0.0801 ms` (PTQ) and `0.0818 ms` (QAT).
- **Note on QAT drift:** `QAT_INT8` max logit drift (`1.6817`) is measured against the un-tuned FP32 baseline and reflects fine-tuning shift under noisy validation rather than accuracy loss.

## Reproduce
- `make bench`
- Or individual stages: `python -m ml.train_fp32`, `python -m ml.quantize_ptq`, `python -m ml.quantize_qat`, `python run_bench.py`, `python -m ml.layer_error`

Outputs are generated locally under `results/` (`bench.csv`, `layer_error.csv`, and DSP plots).
