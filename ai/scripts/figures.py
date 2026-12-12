"""Report figures from out/results.json and out/scores.npz (synthetic data).

python -m scripts.figures -> out/fig_detection_heatmap.png, out/fig_delay.png, out/fig_trace.png
"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pmdu import detectors as D
OUT = os.path.join(ROOT, "out")

S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

FAULTS = ["cell_resistance_rise", "esc_oscillation", "esc_friction", "payload_overcurrent",
          "rail_degradation", "connector_intermittent", "sensor_drift"]
FLAB = ["cell R rise", "ESC oscill.", "ESC friction", "payload OC", "rail degr.", "connector", "sensor drift"]
DETS = [("fixed_thresholds", "fixed thresholds"), ("sag_compensated", "sag-compensated"),
        ("isolation_forest", "isolation forest"), ("zscore_max", "z-score max"),
        ("autoencoder", "autoencoder"), ("physics_rules", "physics rules"), ("hybrid_rules_ae", "hybrid (rules + AE)")]


def main():
    R = json.load(open(os.path.join(OUT, "results.json")))
    # 1 — detection-rate heatmap
    M = np.array([[R[k]["per_class"][f]["detected"] / R[k]["per_class"][f]["n"] for f in FAULTS] for k, _ in DETS])
    fa = [R[k]["false_alarms_per_10h"] for k, _ in DETS]
    cmap = LinearSegmentedColormap.from_list("seq", ["#f3f7fd", "#9cc4f1", "#257de0", "#0b3d7a"])
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}".rstrip("0").rstrip(".") if M[i, j] not in (0, 1) else f"{int(M[i, j])}",
                    ha="center", va="center", fontsize=8, color="white" if M[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(FAULTS)), FLAB, rotation=0, fontsize=8)
    ylab = [f"{n}  ({f:.1f} FA/10 h)" if f is not None else n for (_, n), f in zip(DETS, fa)]
    ax.set_yticks(range(len(DETS)), ylab, fontsize=8)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title("Detected share of test fault flights (14 per class), synthetic S1000 data", fontsize=9, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_detection_heatmap.png"), dpi=160); plt.close(fig)

    # 2 — median delay: rules vs AE vs hybrid
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    w = 0.26; x = np.arange(len(FAULTS))
    for k, (key, name, c) in enumerate([("physics_rules", "physics rules", S1), ("autoencoder", "autoencoder", S2),
                                        ("hybrid_rules_ae", "hybrid", S3)]):
        v = [R[key]["per_class"][f]["median_delay_s"] or np.nan for f in FAULTS]
        ax.bar(x + (k - 1) * (w + 0.02), v, w, color=c, label=name, edgecolor="white", linewidth=1)
    ax.set_xticks(x, FLAB, fontsize=8); ax.set_ylabel("median delay after onset [s]")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    ax.set_title("Detection delay (lower is earlier); faults ramp in over 40–110 s", fontsize=9, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_delay.png"), dpi=160); plt.close(fig)

    # 3 — score trace on one oscillation test flight
    Z = np.load(os.path.join(OUT, "scores.npz"))
    fl = json.load(open(os.path.join(OUT, "flights.json")))["flights"]
    fid = next(i for i, f in enumerate(fl) if f["split"] == "test" and f.get("fault") == "esc_oscillation")
    m = Z["fid"] == fid
    t = np.arange(m.sum()) * 0.1
    r = Z["physics_rules"][m] / R["physics_rules"]["tau"]      # saved scores are already smoothed
    a = Z["autoencoder"][m] / R["autoencoder"]["tau"]
    on = fl[fid]["onset_s"]
    fig, ax = plt.subplots(figsize=(7.6, 2.8))
    r, a = np.clip(r, 0.05, None), np.clip(a, 0.05, None)
    ax.plot(t, r, color=S1, lw=1.4, label="physics rules (score / own threshold)")
    ax.plot(t, a, color=S2, lw=1.4, label="autoencoder (error / threshold)")
    ax.axhline(1, color=INK2, lw=1, ls="--"); ax.text(t[-1], 1.05, "alarm threshold", ha="right", fontsize=8, color=INK2)
    if on is not None:
        ax.axvline(on, color=INK2, lw=1, ls=":"); ax.text(on + 2, 0.07, "fault onset", fontsize=8, color=INK2)
    ax.set_yscale("log"); ax.set_ylim(0.05, None); ax.set_xlabel("flight time [s]"); ax.set_ylabel("normalised score")
    ax.yaxis.grid(True, color=GRID); ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("One test flight with an ESC oscillation fault (synthetic)", fontsize=9, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_trace.png"), dpi=160); plt.close(fig)
    print("ok")


if __name__ == "__main__":
    main()
