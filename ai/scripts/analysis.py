"""Data analysis of the simulated PMDU data set and of the detectors' behaviour.

python -m scripts.analysis      -> out/analysis/*.png + out/analysis/summary.json
The notebook notebooks/01_data_analysis.ipynb calls the same functions and explains each result.
All data are SIMULATED (pmdu/sim.py).
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pmdu import detectors as D
from pmdu.features import FEATURE_NAMES, GROUPS

OUT = os.path.join(ROOT, "out")
AN = os.path.join(OUT, "analysis")
FAULTS = ["cell_resistance_rise", "esc_oscillation", "esc_friction", "payload_overcurrent",
          "rail_degradation", "connector_intermittent", "sensor_drift"]
FLAB = {"cell_resistance_rise": "cell R rise", "esc_oscillation": "ESC oscillation", "esc_friction": "ESC friction",
        "payload_overcurrent": "payload overcurrent", "rail_degradation": "rail degradation",
        "connector_intermittent": "connector", "sensor_drift": "sensor drift"}
S1, S2, S3, INK, INK2, GRID = "#257de0", "#f47230", "#00a37a", "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f3f7fd", "#9cc4f1", "#257de0", "#0b3d7a"])
DIV = LinearSegmentedColormap.from_list("div", ["#b3401c", "#f4b08e", "#f2f2f2", "#9cc4f1", "#1d5fa8"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110})
WIN_S = 0.1


def load_all():
    d = np.load(os.path.join(OUT, "dataset.npz"))
    fl = json.load(open(os.path.join(OUT, "flights.json")))["flights"]
    sc = np.load(os.path.join(OUT, "scores.npz"))
    res = json.load(open(os.path.join(OUT, "results.json")))
    return dict(X=d["X"], y=d["y"], armed=d["armed"], fid=d["fid"], flights=fl, scores=sc, results=res)


def _save(fig, name):
    os.makedirs(AN, exist_ok=True)
    fig.tight_layout()
    p = os.path.join(AN, name)
    fig.savefig(p, dpi=150)
    return p


# ----------------------------------------------------------------- 1. data set overview
def overview(A):
    fl = A["flights"]
    rows = {}
    for f in fl:
        key = (f["preset"], f["split"], "nominal" if not f["fault"] else "fault")
        r = rows.setdefault(key, [0, 0.0])
        r[0] += 1
        r[1] += f["n_win"] * WIN_S / 3600
    return [dict(preset=k[0], split=k[1], kind=k[2], flights=v[0], hours=round(v[1], 2)) for k, v in sorted(rows.items())]


# ----------------------------------------------------------------- 2. which feature shows which fault
def effect_sizes(A, preset="s1000_6s"):
    """Robust effect size per feature and fault class:
    (median over late-fault windows - nominal median) / nominal MAD, on armed test windows.
    'late' = second half of the ramp and after, where the fault is clearly present."""
    X, fid, armed, fl = A["X"], A["fid"], A["armed"], A["flights"]
    ids_nom = [i for i, f in enumerate(fl) if f["split"] == "test" and f["preset"] == preset and not f["fault"]]
    mnom = np.isin(fid, ids_nom) & (armed == 1)
    med = np.median(X[mnom], 0)
    mad = 1.4826 * np.median(np.abs(X[mnom] - med), 0) + 1e-9
    E = np.zeros((len(FAULTS), X.shape[1]))
    for ci, c in enumerate(FAULTS):
        parts = []
        for i, f in enumerate(fl):
            if f["split"] != "test" or f["preset"] != preset or f["fault"] != c:
                continue
            sel = np.flatnonzero((fid == i) & (armed == 1))
            t = (sel - sel[0]) * WIN_S if len(sel) else sel
            k0 = int((f["onset_s"] + 0.5 * f["ramp_s"] - f.get("arm_t", 0)) / WIN_S)
            parts.append(X[sel[max(0, k0):]])
        Xc = np.concatenate(parts)
        E[ci] = (np.median(Xc, 0) - med) / mad
    return E


def plot_effect_sizes(E):
    Ea = np.sign(E) * np.log10(1 + np.abs(E))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    lim = np.abs(Ea).max()
    ax.imshow(Ea, cmap=DIV, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(len(FAULTS)), [FLAB[f] for f in FAULTS])
    ax.set_xticks(range(len(FEATURE_NAMES)), FEATURE_NAMES, rotation=70, ha="right", fontsize=7.5)
    for i in range(E.shape[0]):
        for j in range(E.shape[1]):
            if abs(E[i, j]) >= 3:
                ax.text(j, i, f"{E[i, j]:.0f}" if abs(E[i, j]) < 100 else "≫", ha="center", va="center",
                        fontsize=6.5, color="white" if abs(Ea[i, j]) > 0.6 * lim else INK)
    ax.tick_params(length=0)
    [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title("How far each feature moves under each fault, simulated test flights\n"
                 "robust z = median shift in nominal MADs; blue up, red down; |z| ≥ 3 labelled, ≫ = over 100",
                 fontsize=9, loc="left", color=INK)
    return _save(fig, "a1_effect_sizes.png")


def top_features(E, k=3):
    return {FLAB[c]: [(FEATURE_NAMES[j], round(float(E[i, j]), 1)) for j in np.argsort(-np.abs(E[i]))[:k]]
            for i, c in enumerate(FAULTS)}


# ----------------------------------------------------------------- 3. redundancy between features
def correlation(A, preset="s1000_6s"):
    X, fid, armed, fl = A["X"], A["fid"], A["armed"], A["flights"]
    ids = [i for i, f in enumerate(fl) if f["split"] == "train" and f["preset"] == preset]
    m = np.isin(fid, ids) & (armed == 1)
    Xn = X[m][:: 5]
    sd = Xn.std(0)
    keep = sd > 1e-9
    C = np.full((X.shape[1], X.shape[1]), np.nan)
    C[np.ix_(keep, keep)] = np.corrcoef(Xn[:, keep].T)
    pairs = [(FEATURE_NAMES[i], FEATURE_NAMES[j], round(float(C[i, j]), 3))
             for i in range(len(C)) for j in range(i + 1, len(C)) if np.isfinite(C[i, j]) and abs(C[i, j]) > 0.95]
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.imshow(C, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURE_NAMES)), FEATURE_NAMES, rotation=80, fontsize=6.5)
    ax.set_yticks(range(len(FEATURE_NAMES)), FEATURE_NAMES, fontsize=6.5)
    ax.tick_params(length=0)
    [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title("Correlation between features on nominal flights (blue +1, red −1)", fontsize=9, loc="left", color=INK)
    return _save(fig, "a2_correlation.png"), sorted(pairs, key=lambda p: -abs(p[2])), \
        [FEATURE_NAMES[i] for i in np.flatnonzero(~keep)]


# ----------------------------------------------------------------- 4. operating curves
def _persist_max(s, M=3):
    return D.run_min(s, M).max() if len(s) >= M else 0.0


def operating_curve(A, name, n=60):
    """Flight-level detection rate vs false alarms per 10 h on the S1000 test set when the
    threshold is swept (same smoothing and 3-window persistence as the deployed rule). Protocol v3:
    false alarms = events on fully nominal test flights / their hours; detection = an alarm event that starts
    at or after onset."""
    sc, fid, fl, armed = A["scores"][name], A["fid"], A["flights"], A["armed"]
    nom, flt = [], []
    for i, f in enumerate(fl):
        if f["split"] != "test" or f["preset"] != "s1000_6s":
            continue
        s = sc[fid == i]
        if not f["fault"]:
            nom.append(s)
        else:
            on = int(f["onset_s"] / WIN_S)
            flt.append((s[:on], s[on:]))
    hours = sum(len(s) for s in nom) * WIN_S / 3600
    tau0 = A["results"][name]["tau"]
    taus = tau0 * np.logspace(-0.6, 0.6, n)
    det, fa = [], []
    for t in taus:
        ev = sum(D.count_alarm_events(s, t) for s in nom)
        fa.append(ev / hours * 10)
        det.append(np.mean([D.first_new_alarm(np.r_[a, b], t, start=len(a)) is not None for a, b in flt]))
    return taus / tau0, np.array(det), np.array(fa)


def plot_operating(A):
    """Threshold sensitivity: what happens if the threshold were set lower or higher than chosen."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    out = {}
    for name, lab, c in (("physics_rules", "physics rules", S1), ("autoencoder", "autoencoder", S2),
                         ("hybrid_rules_ae", "hybrid", S3)):
        rel, det, fa = operating_curve(A, name)
        out[name] = dict(rel=rel.tolist(), det=det.tolist(), fa=fa.tolist())
        a1.plot(rel, np.maximum(fa, 0.05), color=c, lw=2, label=lab)
        a2.plot(rel, det * 100, color=c, lw=2, label=lab)
    for ax in (a1, a2):
        ax.axvline(1, color=INK2, ls="--", lw=1); ax.set_xscale("log"); ax.grid(alpha=.3)
        ax.set_xlabel("threshold / chosen threshold")
        ax.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a1.set_yscale("log"); a1.set_ylabel("false alarms per 10 h (0 drawn at 0.05)")
    a1.axhline(1, color="#e8251a", lw=1); a1.text(0.27, 1.3, "ER-6 limit", fontsize=8, color="#e8251a")
    a2.set_ylabel("faulty flights detected [%]"); a2.set_ylim(0, 103); a2.legend(frameon=False, loc="lower left")
    a1.set_title("False alarms vs threshold (rules line lies under hybrid)", fontsize=9, loc="left", color=INK)
    a2.set_title("Detection vs threshold", fontsize=9, loc="left", color=INK)
    return _save(fig, "a3_threshold_sensitivity.png"), out


# ----------------------------------------------------------------- 5. how close nominal flights get to an alarm
def nominal_margin(A):
    sc, fid, fl = A["scores"], A["fid"], A["flights"]
    out = {}
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for k, (name, lab, c) in enumerate((("physics_rules", "physics rules", S1), ("autoencoder", "autoencoder", S2),
                                        ("hybrid_rules_ae", "hybrid", S3))):
        tau = A["results"][name]["tau"]
        m = [_persist_max(sc[name][fid == i]) / tau for i, f in enumerate(fl)
             if f["split"] == "test" and f["preset"] == "s1000_6s" and not f["fault"]]
        out[name] = dict(max=float(np.max(m)), median=float(np.median(m)))
        ax.scatter(m, np.full(len(m), k) + np.random.default_rng(k).uniform(-.15, .15, len(m)), s=18, color=c,
                   alpha=.8, edgecolors="none")
    ax.axvline(1, color="#e8251a", lw=1.2); ax.text(1.01, 2.35, "alarm", fontsize=8, color="#e8251a")
    ax.set_yticks([0, 1, 2], ["physics rules", "autoencoder", "hybrid"]); ax.set_xlabel("highest persisted score / threshold")
    ax.grid(axis="x", alpha=.3)
    ax.set_title("Each dot = one nominal test flight: how close it came to a false alarm", fontsize=9, loc="left", color=INK)
    return _save(fig, "a4_nominal_margin.png"), out


# ----------------------------------------------------------------- 6. how developed is the fault at the alarm
def progress_at_alarm(A):
    det = A["results"]["_details"]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    out = {}
    for k, c in enumerate(FAULTS):
        for off, (name, col) in zip((-0.18, 0.18), (("physics_rules", S1), ("hybrid_rules_ae", S3))):
            p = [r["progress_at_alarm"] * 100 for r in det[name][c] if r["detected"]]
            out.setdefault(name, {})[FLAB[c]] = float(np.median(p)) if p else None
            ax.scatter(np.full(len(p), k + off) + np.random.default_rng(k).uniform(-.07, .07, len(p)), p, s=14,
                       color=col, alpha=.75, edgecolors="none", label=None)
    ax.scatter([], [], color=S1, label="physics rules"); ax.scatter([], [], color=S3, label="hybrid")
    ax.set_xticks(range(len(FAULTS)), [FLAB[f] for f in FAULTS], fontsize=8)
    ax.set_ylabel("fault ramp completed at alarm [%]"); ax.set_ylim(-3, 103); ax.grid(axis="y", alpha=.3)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_title("How far the fault had developed when the alarm came (lower = earlier warning)", fontsize=9,
                 loc="left", color=INK)
    return _save(fig, "a5_progress_at_alarm.png"), out


# ----------------------------------------------------------------- 7. does severity change the delay
def severity_vs_delay(A, name="hybrid_rules_ae"):
    det, fl = A["results"]["_details"][name], A["flights"]
    test_f = {c: [f for f in fl if f["split"] == "test" and f["preset"] == "s1000_6s" and f["fault"] == c] for c in FAULTS}
    rows = []
    for c in FAULTS:
        for f, r in zip(test_f[c], det[c]):
            if r["detected"]:
                rows.append((c, f["severity"], r["delay_s"]))
    corr = {}
    for c in FAULTS:
        s = np.array([(a, b) for cc, a, b in rows if cc == c])
        if len(s) > 3:
            corr[FLAB[c]] = float(np.corrcoef(np.argsort(np.argsort(s[:, 0])), np.argsort(np.argsort(s[:, 1])))[0, 1])
    return corr


# ----------------------------------------------------------------- 7b. ESC faults: right branch?
def esc_branch_accuracy(A):
    """For ESC faults, share of AE-alarmed windows where the branch choice is right, GIVEN that the fault is
    known to be in the ESC family: AE alone (ESC A vs ESC B group error) vs the rules' branch (D.esc_branch).
    This is not the end-to-end explanation accuracy; that is in scripts/explain_eval.py."""
    import pickle
    rules = pickle.load(open(os.path.join(OUT, "models", "physics_rules.pkl"), "rb"))
    pr = D.PhysicsRules(); pr.stats = rules["rules"]; pr.tau = rules["tau"]
    import tensorflow as tf
    dep = json.load(open(os.path.join(OUT, "models", "deploy_params.json")))
    mu, sd = np.array(dep["mu"]), np.array(dep["sd"])
    ae = tf.keras.models.load_model(os.path.join(OUT, "models", "pmdu_ae.keras"))
    X, fid, fl, sc = A["X"], A["fid"], A["flights"], A["scores"]
    tau = A["results"]["autoencoder"]["tau"]
    out = {}
    for c in ("esc_oscillation", "esc_friction"):
        ok = ok2 = n = 0
        for i, f in enumerate(fl):
            if f["split"] != "test" or f["preset"] != "s1000_6s" or f["fault"] != c:
                continue
            sel = np.flatnonzero(fid == i)
            w = sel[int(f["onset_s"] / WIN_S):]
            w = w[sc["autoencoder"][w] > tau]
            if not len(w):
                continue
            Z = np.clip((X[w] - mu) / sd, -D.Z_CLIP, D.Z_CLIP)
            ge = D.group_errors(Z, ae.predict(Z, batch_size=4096, verbose=0))
            guess = np.where(ge["ESC A"] > ge["ESC B"], "A", "B")
            br = D.esc_branch(pr.normalized(X[w]))
            ok += int((guess == f["branch"]).sum()); ok2 += int((np.where(br == 0, "A", "B") == f["branch"]).sum()); n += len(w)
        out[FLAB[c]] = dict(ae_only=ok / max(n, 1), with_rules=ok2 / max(n, 1))
    return out


# ----------------------------------------------------------------- 8. explanation: which group the AE blames
def explanation_matrix(A):
    import tensorflow as tf
    dep = json.load(open(os.path.join(OUT, "models", "deploy_params.json")))
    mu, sd = np.array(dep["mu"]), np.array(dep["sd"])
    ae = tf.keras.models.load_model(os.path.join(OUT, "models", "pmdu_ae.keras"))
    X, fid, fl, sc = A["X"], A["fid"], A["flights"], A["scores"]
    groups = [g for g in GROUPS if g != "context"]
    M = np.zeros((len(FAULTS), len(groups)))
    tau = A["results"]["autoencoder"]["tau"]
    for ci, c in enumerate(FAULTS):
        for i, f in enumerate(fl):
            if f["split"] != "test" or f["preset"] != "s1000_6s" or f["fault"] != c:
                continue
            sel = np.flatnonzero(fid == i)
            on = int(f["onset_s"] / WIN_S)
            w = sel[on:][sc["autoencoder"][sel[on:]] > tau]          # windows where the AE is above threshold
            if not len(w):
                continue
            Z = np.clip((X[w] - mu) / sd, -D.Z_CLIP, D.Z_CLIP)
            R = ae.predict(Z, batch_size=4096, verbose=0)
            ge = D.group_errors(Z, R)
            top = np.argmax(np.vstack([ge[g] for g in groups]), 0)
            M[ci] += np.bincount(top, minlength=len(groups))
    M = M / np.maximum(M.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.imshow(M, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] >= 0.05:
                ax.text(j, i, f"{M[i, j] * 100:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] > .55 else INK)
    ax.set_xticks(range(len(groups)), groups, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(FAULTS)), [FLAB[f] for f in FAULTS], fontsize=8)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title("Which sub-system the autoencoder blames, per true fault class (% of alarmed windows)", fontsize=9,
                 loc="left", color=INK)
    return _save(fig, "a6_explanation.png"), {FLAB[c]: dict(zip(groups, np.round(M[i], 3).tolist())) for i, c in enumerate(FAULTS)}


def main():
    A = load_all()
    S = {"overview": overview(A)}
    E = effect_sizes(A); plot_effect_sizes(E); S["top_features"] = top_features(E)
    _, pairs, const = correlation(A); S["redundant_pairs"] = pairs; S["constant_features"] = const
    _, S["operating"] = plot_operating(A)
    _, S["nominal_margin"] = nominal_margin(A)
    _, S["progress_median_pct"] = progress_at_alarm(A)
    S["severity_delay_spearman"] = severity_vs_delay(A)
    _, S["explanation"] = explanation_matrix(A)
    S["esc_branch_accuracy_given_esc"] = esc_branch_accuracy(A)   # branch only, ESC family assumed known
    e2e = os.path.join(AN, "explanation_end_to_end.json")
    if os.path.exists(e2e):                                         # from scripts/explain_eval.py
        E2 = json.load(open(e2e))
        S["explanation_end_to_end"] = {m: {k: v["share"] for k, v in E2[m].items()}
                                       for m in ("ae_only", "ae_branchfix", "driver")}
        if "first_alarm" in E2:
            S["explanation_first_alarm"] = {m: {k: f'{v["correct"]}/{v["flights"]}' for k, v in d.items()}
                                            for m, d in E2["first_alarm"].items()}
    S["window_auroc"] = {k: A["results"][k].get("window_auroc") for k in
                         ["fixed_thresholds", "sag_compensated", "zscore_max", "isolation_forest", "physics_rules",
                          "autoencoder", "hybrid_rules_ae"]}
    op = S["operating"]
    S["operating_at_1fa"] = {k: float(max([d for d, f in zip(v["det"], v["fa"]) if f <= 1.0] or [0])) for k, v in op.items()}
    json.dump(S, open(os.path.join(AN, "summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in S.items() if k != "operating"}, indent=1)[:6000])


if __name__ == "__main__":
    main()
