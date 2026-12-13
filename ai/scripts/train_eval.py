"""Train the autoencoder, tune every detector at the same false-alarm target, evaluate (CDR ER-6 method).

python -m scripts.train_eval      -> out/results.json, out/models/*, out/runs/<time>/run.json + history.csv
python -m scripts.train_eval --keep-ae out/models_v1_2
                                  keep a trained autoencoder (its standardizer, weights and INT8 file) and only
                                  re-fit the rules and re-set every threshold on the current calibration flights

Every run writes a log: data per split (flights, hours, windows), training windows used, epochs, loss per epoch,
wall time per stage, thresholds, headline results, library versions and the git commit if available.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from pmdu.features import FEATURE_NAMES, GROUPS
from pmdu.sim import FAULT_TYPES
from pmdu import detectors as D

OUT = os.path.join(ROOT, "out")
MOD = os.path.join(OUT, "models")
os.makedirs(MOD, exist_ok=True)
M_PERSIST = 3
WIN_S = 0.1
EXPECTED_GROUP = {   # where a correct explanation should point
    "cell_resistance_rise": {"battery"},
    "esc_oscillation": {"ESC A", "ESC B", "ESC balance"},
    "esc_friction": {"ESC A", "ESC B", "ESC balance"},
    "payload_overcurrent": {"camera rail"},
    "rail_degradation": {"FC rail"},
    "connector_intermittent": {"battery", "pack current"},
    "sensor_drift": {"pack current"},
}


def load():
    z = np.load(os.path.join(OUT, "dataset.npz"))
    meta = json.load(open(os.path.join(OUT, "flights.json")))
    return z["X"], z["y"], z["armed"], z["fid"], meta["flights"]


def auroc(scores, labels):
    from sklearn.metrics import roc_auc_score
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


# Calibration rule (v1.3). The threshold sits just above the (CAL_ALLOW + 1)-th highest per-flight maximum on the
# healthy threshold-setting flights. For a new healthy flight from the same population, the chance of exceeding it
# is (CAL_ALLOW + 1) / (N + 1). With N = 325 six-minute flights and CAL_ALLOW = 1 that is 2/326 per flight, about
# 0.6 alarms per 10 h, below the 1 per 10 h of ER-6. CAL_ALLOW = 0 (the earlier rule) lets one extreme healthy
# flight set the threshold. With only 25 flights the earlier rule allowed about 1/26 per flight, ~3.8 per 10 h.
CAL_ALLOW = 1


def tune_tau(score_by_flight, M=M_PERSIST, margin=1.02, allow=0):
    """Threshold above all but `allow` of the healthy calibration flights (same rule for every detector)."""
    peaks = np.sort([np.max(D.run_min(s, M)) for s in score_by_flight])
    worst = peaks[-(allow + 1)] if len(peaks) > allow else peaks[-1]
    return worst * margin if worst > 0 else worst + 1e-6


def evaluate(name, score, fid, flights, idx_test, tau, X=None, groups_fn=None):
    """Flight-level evaluation (protocol v3).
    - Primary false-alarm rate: alarm events on fully nominal test flights / their armed-or-not recording hours.
    - Pre-onset false alarms on faulty flights: reported separately with their own hours.
    - Detection: an alarm event that STARTS at or after the fault onset (an alarm running from before onset is not a
      detection). Zero observed events: one-sided 95 % upper bound -10 ln(0.05) / T per 10 h (constant-rate assumption)."""
    res = {"per_class": {}, "nominal": {}}
    nom_events, nom_hours, pre_events, pre_hours = 0, 0.0, 0, 0.0
    per = {f: [] for f in FAULT_TYPES}
    expl_ok, expl_n = 0, 0
    for k in idx_test:
        m = flights[k]
        sel = np.flatnonzero(fid == k)
        s = score[sel]
        if m["fault"] is None:
            nom_events += D.count_alarm_events(s, tau)
            nom_hours += len(sel) * WIN_S / 3600
            continue
        on = int(m["onset_s"] / WIN_S)
        pre_hours += on * WIN_S / 3600
        npre = D.count_alarm_events(s[:on], tau)
        pre_events += npre
        a = D.first_new_alarm(s, tau, start=on)
        rec = dict(detected=a is not None, false_alarm_before=npre > 0, seed=m.get("seed"))
        if a is not None:
            rec["delay_s"] = (a - on) * WIN_S
            rec["progress_at_alarm"] = float(min(1.0, (a - on) * WIN_S / m["ramp_s"]))
            if groups_fn is not None:
                ge = groups_fn(sel[a:a + 5])
                top = max(ge, key=lambda g: ge[g])
                rec["explained_as"] = top
                expl_n += 1
                expl_ok += top in EXPECTED_GROUP[m["fault"]]
        per[m["fault"]].append(rec)
    for f, recs in per.items():
        det = [r for r in recs if r["detected"]]
        res["per_class"][f] = dict(
            n=len(recs), detected=len(det),
            median_delay_s=float(np.median([r["delay_s"] for r in det])) if det else None,
            median_progress=float(np.median([r["progress_at_alarm"] for r in det])) if det else None)
    res["nominal_false_alarm_events"] = nom_events
    res["nominal_hours"] = nom_hours
    res["false_alarms_per_10h"] = nom_events / nom_hours * 10
    res["false_alarms_per_10h_upper95"] = float(-np.log(0.05) / nom_hours * 10) if nom_events == 0 else None
    res["preonset_false_alarm_events"] = pre_events
    res["preonset_hours"] = pre_hours
    tot = sum(v["n"] for v in res["per_class"].values())
    res["detection_rate"] = sum(v["detected"] for v in res["per_class"].values()) / tot
    res["detected"] = sum(v["detected"] for v in res["per_class"].values())
    res["n_faulty"] = tot
    if expl_n:
        res["explanation_accuracy_first5"] = expl_ok / expl_n
    res["tau"] = float(tau)
    res["_recs"] = per
    return res


class RunLog:
    """Small training log written to out/runs/<UTC time>/."""
    def __init__(self):
        self.t0 = time.time()
        self.last = self.t0
        self.stages = {}
        self.info = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def stage(self, name):
        now = time.time()
        self.stages[name] = round(now - self.last, 1)
        self.last = now
        print(f"[{name}] {self.stages[name]:.0f}s")

    def save(self, history=None):
        import platform, subprocess
        try:
            commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                    text=True, timeout=10).stdout.strip() or None
        except Exception:
            commit = None
        try:   # a run on uncommitted changes is not the recorded commit
            dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                                        text=True, timeout=10).stdout.strip())
        except Exception:
            dirty = None
        import tensorflow as tf, sklearn
        self.info.update(git_commit=commit, git_dirty=dirty, total_s=round(time.time() - self.t0, 1), stages_s=self.stages,
                         python=platform.python_version(), numpy=np.__version__, tensorflow=tf.__version__,
                         sklearn=sklearn.__version__, machine=platform.machine(), cpus=os.cpu_count())
        folder = os.path.join(OUT, "runs", self.info["started_utc"].replace(":", "").replace("-", ""))
        os.makedirs(folder, exist_ok=True)
        json.dump(self.info, open(os.path.join(folder, "run.json"), "w"), indent=1, default=float)
        if history:
            keys = list(history)
            with open(os.path.join(folder, "history.csv"), "w") as f:
                f.write("epoch," + ",".join(keys) + "\n")
                for e in range(len(history[keys[0]])):
                    f.write(f"{e + 1}," + ",".join(f"{history[k][e]:.6g}" for k in keys) + "\n")
        print("run log ->", folder)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-ae", default=None, help="folder with pmdu_ae.keras, pmdu_ae_int8.tflite, deploy_params.json")
    args = ap.parse_args()
    t0 = time.time()
    log = RunLog()
    X, y, armed, fid, flights = load()
    split = np.array([f["split"] for f in flights])
    S = lambda name: np.flatnonzero(split == name)
    win_in = lambda ks: np.isin(fid, ks)
    tr, va, te = win_in(S("train")), win_in(S("val")), win_in(S("test"))
    log.info["data"] = {sp: dict(flights=int((split == sp).sum()),
                                 windows=int(win_in(S(sp)).sum()),
                                 hours=round(float(win_in(S(sp)).sum()) * WIN_S / 3600, 2))
                        for sp in sorted(set(split))}
    log.stage("load")
    std = D.Standardizer().fit(X[tr])
    if args.keep_ae:
        kept = json.load(open(os.path.join(args.keep_ae, "deploy_params.json")))
        std.mu, std.sd = np.array(kept["mu"]), np.array(kept["sd"])
    Z = std(X).astype(np.float32)
    rng = np.random.default_rng(0)

    # ---------------- autoencoder
    import tensorflow as tf
    tf.keras.utils.set_random_seed(0)
    tf.config.experimental.enable_op_determinism()      # same data and code -> same weights
    # v1.3: every training window is used (about 40 h); validation loss on a fixed sample of val windows
    tr_idx = rng.permutation(np.flatnonzero(tr))
    va_idx = np.flatnonzero(va); va_idx = rng.choice(va_idx, min(100000, len(va_idx)), replace=False)
    if args.keep_ae:
        ae = tf.keras.models.load_model(os.path.join(args.keep_ae, "pmdu_ae.keras"))
        hist = None
        log.stage("load_autoencoder")
        log.info["autoencoder"] = dict(reused_from=args.keep_ae, note="weights, standardizer and INT8 file kept",
                                       params=int(ae.count_params()))
    else:
        ae = D.build_autoencoder(Z.shape[1])
        hist = ae.fit(Z[tr_idx], Z[tr_idx], validation_data=(Z[va_idx], Z[va_idx]), epochs=40, batch_size=512,
                      verbose=0, callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
        print("AE epochs", len(hist.history["loss"]), "val loss %.4f" % min(hist.history["val_loss"]),
              "%.0fs" % (time.time() - t0))
        log.stage("train_autoencoder")
        log.info["autoencoder"] = dict(train_windows=int(len(tr_idx)), val_windows=int(len(va_idx)), batch_size=512,
                                       epochs_run=len(hist.history["loss"]),
                                       best_epoch=int(np.argmin(hist.history["val_loss"])) + 1,
                                       best_val_loss=float(min(hist.history["val_loss"])),
                                       final_train_loss=float(hist.history["loss"][-1]), params=int(ae.count_params()))
    ae.save(os.path.join(MOD, "pmdu_ae.keras"))
    Rec = ae.predict(Z, batch_size=8192, verbose=0)
    s_ae = ((Z - Rec) ** 2).mean(1)
    gfun = lambda sel: {g: v.mean() for g, v in D.group_errors(Z[sel], Rec[sel]).items()}

    # ---------------- other detectors
    pr = D.PhysicsRules().fit(X[tr]).tune(X[va], fid[va], allow=CAL_ALLOW)
    s_rules = pr(X)
    s_z = np.abs((X - std.mu) / std.sd).max(1)          # unclipped: the z-score baseline must not saturate
    from sklearn.ensemble import IsolationForest
    iso = IsolationForest(n_estimators=150, max_samples=4096, random_state=0, n_jobs=2).fit(Z[tr_idx[:60000]])
    s_iso = -iso.score_samples(Z)
    print("scores done %.0fs" % (time.time() - t0))

    raw = {"fixed_thresholds": D.fixed_thresholds(X), "sag_compensated": D.sag_compensated(X),
           "physics_rules": s_rules, "zscore_max": s_z, "isolation_forest": s_iso, "autoencoder": s_ae}
    # same causal smoothing for the tuned detectors (fixed ones stay as products behave)
    sm = {}
    for k, v in raw.items():
        if k in ("fixed_thresholds", "sag_compensated"):
            sm[k] = v
        else:
            out = np.empty_like(v)
            for f in np.unique(fid):
                sel = fid == f
                out[sel] = D.smooth(v[sel])
            sm[k] = out

    log.stage("score_all_detectors")
    results = {}
    val_ids = S("val")
    # hybrid: physics rules (already normalised, alarm at 1) OR autoencoder (normalised by its own threshold)
    tau_ae = tune_tau([sm["autoencoder"][fid == f] for f in val_ids], allow=CAL_ALLOW)
    sm["hybrid_rules_ae"] = np.maximum(sm["physics_rules"], sm["autoencoder"] / tau_ae)
    raw["hybrid_rules_ae"] = np.maximum(raw["physics_rules"], raw["autoencoder"] / tau_ae)
    for k, v in sm.items():
        tau = 0.5 if k in ("fixed_thresholds", "sag_compensated") else \
            tune_tau([v[fid == f] for f in val_ids], allow=CAL_ALLOW)
        results[k] = evaluate(k, v, fid, flights, S("test"), tau,
                              groups_fn=gfun if k == "autoencoder" else None)
        lab = y[te & (armed == 1)]
        results[k]["window_auroc"] = auroc(raw[k][te & (armed == 1)], lab)
        print(f"{k:18s} det {results[k]['detection_rate']:.2f}  FA/10h {results[k]['false_alarms_per_10h']:.2f}  "
              f"AUROC {results[k]['window_auroc']:.3f}")

    # lead time: AI vs physics rules, on faults both detect
    lead = {}
    for f in FAULT_TYPES:
        row = {}
        for k in ("autoencoder", "hybrid_rules_ae"):
            a = results[k]["_recs"][f]; b = results["physics_rules"]["_recs"][f]
            d = [ra["delay_s"] - rb["delay_s"] for ra, rb in zip(a, b) if ra["detected"] and rb["detected"]]
            row[k] = dict(n=len(d), median_minus_rules_s=float(np.median(d)) if d else None)
        lead[f] = row
    results["lead_vs_rules"] = lead

    log.stage("tune_and_evaluate")
    # ---------------- INT8 model and agreement with float
    # 4000 representative windows: with 400 the calibrated input range could miss the +8 clip on wide features,
    # and the INT8 scores then drift far from the float ones (seen in the first 40 h run)
    rep_idx = rng.choice(tr_idx, 4000, replace=False)
    def rep():
        for i in rep_idx:
            yield [Z[i:i + 1]]
    conv = tf.lite.TFLiteConverter.from_keras_model(ae)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl = open(os.path.join(args.keep_ae, "pmdu_ae_int8.tflite"), "rb").read() if args.keep_ae else conv.convert()
    open(os.path.join(MOD, "pmdu_ae_int8.tflite"), "wb").write(tfl)
    itp = tf.lite.Interpreter(model_content=tfl); itp.allocate_tensors()
    ii, oo = itp.get_input_details()[0], itp.get_output_details()[0]
    (si, zi), (so, zo) = ii["quantization"], oo["quantization"]
    te_idx = np.flatnonzero(te)
    sub = rng.choice(te_idx, 20000, replace=False)
    q = np.clip(np.round(Z[sub] / si + zi), -128, 127).astype(np.int8)
    rq = np.empty_like(Z[sub])
    for j in range(len(sub)):
        itp.set_tensor(ii["index"], q[j:j + 1]); itp.invoke()
        rq[j] = (itp.get_tensor(oo["index"]).astype(np.float32) - zo) * so
    s_q = ((Z[sub] - rq) ** 2).mean(1)
    results["int8"] = dict(bytes=len(tfl), score_corr=float(np.corrcoef(s_q, s_ae[sub])[0, 1]),
                           auroc_float=auroc(s_ae[sub], y[sub]), auroc_int8=auroc(s_q, y[sub]),
                           params=int(ae.count_params()),
                           macs=int(sum(np.prod(w.shape) for w in ae.weights if len(w.shape) == 2)))
    print("int8", results["int8"])
    # inputs for ST Edge AI `validate`: 150 healthy and 150 faulty test windows, standardized and clipped
    te_nom = np.flatnonzero(te & (y == 0)); te_flt = np.flatnonzero(te & (y == 1))
    pick = np.r_[rng.choice(te_nom, 150, replace=False), rng.choice(te_flt, 150, replace=False)]
    np.save(os.path.join(MOD, "pmdu_val_inputs.npy"), Z[pick].reshape(-1, 1, 1, Z.shape[1]).astype(np.float32))
    log.stage("int8")

    # ---------------- portability: S1000 model on a 4S quad, then retrained on 20 quad flights
    port = {}
    qv, qt = S("q_val"), S("q_test")
    Zq = std(X).astype(np.float32)
    s_naive = ((Zq - Rec) ** 2).mean(1)
    sm_naive = np.empty_like(s_naive)
    for f in np.unique(fid):
        sel = fid == f; sm_naive[sel] = D.smooth(s_naive[sel])
    r_naive = evaluate("ae_s1000_on_quad", sm_naive, fid, flights, qt, results["autoencoder"]["tau"])
    port["s1000_model_on_quad"] = {k: r_naive[k] for k in ("detection_rate", "false_alarms_per_10h")}
    qtr = win_in(S("q_train"))
    stdq = D.Standardizer().fit(X[qtr]); Zq = stdq(X).astype(np.float32)
    aeq = D.build_autoencoder(Zq.shape[1])
    qi = np.flatnonzero(qtr); qvi = np.flatnonzero(win_in(qv))
    aeq.fit(Zq[qi], Zq[qi], validation_data=(Zq[qvi], Zq[qvi]), epochs=40, batch_size=512, verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    sq = ((Zq - aeq.predict(Zq, batch_size=8192, verbose=0)) ** 2).mean(1)
    smq = np.empty_like(sq)
    for f in np.unique(fid):
        sel = fid == f; smq[sel] = D.smooth(sq[sel])
    tq = tune_tau([smq[fid == f] for f in qv])
    r_q = evaluate("ae_quad_retrained", smq, fid, flights, qt, tq)
    port["retrained_on_20_quad_flights"] = {k: r_q[k] for k in ("detection_rate", "false_alarms_per_10h")}
    port["retrained_per_class"] = {k: v["detected"] / v["n"] for k, v in r_q["per_class"].items()}
    results["portability"] = port
    print("portability", port)
    log.stage("portability")

    # ---------------- save
    deploy = dict(features=FEATURE_NAMES, mu=std.mu.tolist(), sd=std.sd.tolist(), z_clip=D.Z_CLIP,
                  tau=results["autoencoder"]["tau"], tau_hybrid=results["hybrid_rules_ae"]["tau"], smooth_windows=5, persist_windows=M_PERSIST,
                  window_ms=100, fs_hz=5000, groups=GROUPS,
                  calibration=json.load(open(os.path.join(OUT, "calibration.json")))["s1000_6s"])
    json.dump(deploy, open(os.path.join(MOD, "deploy_params.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, "scores.npz"), fid=fid, y=y, armed=armed,
                        **{k: v.astype(np.float32) for k, v in sm.items()})
    import pickle
    pickle.dump(dict(rules=pr.stats, tau=pr.tau), open(os.path.join(MOD, "physics_rules.pkl"), "wb"))
    clean = {k: {kk: vv for kk, vv in v.items() if kk != "_recs"} if isinstance(v, dict) else v
             for k, v in results.items()}
    clean["_details"] = {k: results[k]["_recs"] for k in ("autoencoder", "physics_rules", "hybrid_rules_ae")}
    json.dump(clean, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
    log.stage("save")
    log.info["calibration_rule"] = dict(allow=CAL_ALLOW, calibration_flights=int(len(val_ids)),
                                        expected_per_flight=(CAL_ALLOW + 1) / (len(val_ids) + 1))
    log.info["thresholds"] = {k: results[k]["tau"] for k in results if isinstance(results[k], dict) and "tau" in results[k]}
    log.info["test_set_original"] = {k: dict(detected=results[k]["detected"], n_faulty=results[k]["n_faulty"],
                                             nominal_false_alarm_events=results[k]["nominal_false_alarm_events"])
                                     for k in ("physics_rules", "autoencoder", "hybrid_rules_ae")}
    log.save(hist.history if hist else None)
    print("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
