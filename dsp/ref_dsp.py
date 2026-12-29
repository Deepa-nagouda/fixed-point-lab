from pathlib import Path
import numpy as np
from scipy import signal

FS = 16000.0
NYQUIST = FS / 2.0
N_SAMPLES = 1024
FIR_TAPS = 64
FIR_CUTOFF = 6500.0


def float_to_q15(x: np.ndarray) -> np.ndarray:
    """Convert float values in [-1.0, +0.999969] to Q15 int16."""
    arr = np.asarray(x, dtype=np.float32)
    clipped = np.clip(arr, -1.0, 32767.0 / 32768.0)
    return np.rint(clipped * 32768.0).astype(np.int16)


def q15_to_float(q: np.ndarray) -> np.ndarray:
    """Convert Q15 int16 back to float32."""
    return np.asarray(q, dtype=np.int16).astype(np.float32) / 32768.0


def rfft_magnitude_db(x: np.ndarray, fs: float = FS) -> tuple[np.ndarray, np.ndarray]:
    """Compute one-sided FFT magnitude spectrum in dB relative to peak."""
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    mag = np.abs(spec) / max(len(x) / 2.0, 1.0)
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    return freqs, mag_db


def design_fir_lowpass(num_taps: int = FIR_TAPS, cutoff: float = FIR_CUTOFF, fs: float = FS):
    """Design FIR low-pass filter coefficients in FP32 and Q15."""
    h_float = signal.firwin(num_taps, cutoff, fs=fs, window="hann").astype(np.float32)
    h_q15 = float_to_q15(h_float)
    return h_float, h_q15


def run_phase1(out_dir: Path = Path("results"), data_dir: Path = Path("data")) -> dict:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    t = np.arange(N_SAMPLES, dtype=np.float32) / FS

    # 1. Clean multi-tone signal below Nyquist (8 kHz)
    clean_signal = (
        0.45 * np.sin(2.0 * np.pi * 1000.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 3500.0 * t)
    ).astype(np.float32)

    # 2. Aliasing demo: add 10 kHz tone -> folds to |16k - 10k| = 6 kHz
    alias_tone = 0.25 * np.sin(2.0 * np.pi * 10000.0 * t).astype(np.float32)
    aliased_signal = (clean_signal + alias_tone).astype(np.float32)

    h_float, h_q15 = design_fir_lowpass(FIR_TAPS, FIR_CUTOFF, FS)
    filtered_signal = signal.lfilter(h_float, [1.0], aliased_signal).astype(np.float32)

    f_raw, db_raw = rfft_magnitude_db(aliased_signal, FS)
    f_flt, db_flt = rfft_magnitude_db(filtered_signal, FS)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(f_raw / 1000.0, db_raw)
    axes[0].set_title("Aliasing Demo: 1 kHz + 3.5 kHz + 10 kHz (folds to 6 kHz)")
    axes[0].set_ylabel("Magnitude (dB)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(f_flt / 1000.0, db_flt)
    axes[1].set_title(f"After {FIR_TAPS}-Tap FIR Low-Pass Filter ({FIR_CUTOFF/1000:.1f} kHz)")
    axes[1].set_xlabel("Frequency (kHz)")
    axes[1].set_ylabel("Magnitude (dB)")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "aliasing_demo.png", dpi=150)
    plt.close(fig)

    # 3. Windowing demo: non-integer-bin frequency (1337.5 Hz)
    leak_tone = 0.8 * np.sin(2.0 * np.pi * 1337.5 * t).astype(np.float32)
    rect_win = np.ones(N_SAMPLES, dtype=np.float32)
    hann_win = signal.windows.hann(N_SAMPLES, sym=False).astype(np.float32)

    f_rect, db_rect = rfft_magnitude_db(leak_tone * rect_win, FS)
    f_hann, db_hann = rfft_magnitude_db(leak_tone * hann_win, FS)

    # Measure sidelobe leakage outside +/- 250 Hz around the peak
    peak_f = f_rect[np.argmax(db_rect)]
    sidelobe_mask = np.abs(f_rect - peak_f) > 250.0
    max_sidelobe_rect = float(np.max(db_rect[sidelobe_mask]))
    max_sidelobe_hann = float(np.max(db_hann[sidelobe_mask]))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(f_rect / 1000.0, db_rect, label=f"Rectangular (max sidelobe: {max_sidelobe_rect:.1f} dB)")
    ax.plot(f_hann / 1000.0, db_hann, label=f"Hann (max sidelobe: {max_sidelobe_hann:.1f} dB)")
    ax.set_xlim(0, 4.0)
    ax.set_ylim(-110, 5)
    ax.set_title("Spectral Leakage: Rectangular vs. Hann Window (1337.5 Hz)")
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "windowing_demo.png", dpi=150)
    plt.close(fig)

    # Save deterministic vectors for Phase 2 (C & CMSIS-DSP verification)
    np.save(data_dir / "test_signal_f32.npy", clean_signal)
    np.save(data_dir / "test_signal_q15.npy", float_to_q15(clean_signal))
    np.save(data_dir / "fir_taps_f32.npy", h_float)
    np.save(data_dir / "fir_taps_q15.npy", h_q15)

    return {
        "max_sidelobe_rect_db": max_sidelobe_rect,
        "max_sidelobe_hann_db": max_sidelobe_hann,
        "sidelobe_reduction_db": max_sidelobe_rect - max_sidelobe_hann,
    }


if __name__ == "__main__":
    summary = run_phase1()
    print("Phase 1 complete:", summary)