"""Does more healthy training data help? Learning curve for the autoencoder.

The autoencoder is trained on the first 50, 100, 200 and 400 healthy training flights (about 5, 10, 20 and 40 h),
always with the same architecture, seed and settings as scripts/train_eval.py. For each size:
  * its threshold is set on the same healthy threshold-setting flights (split "val");
  * the physics rules stay fixed (fitted on all training flights), so only the autoencoder changes;
  * it is evaluated on held-out set A (scripts/holdout_eval.py): 98 faulty flights and 30 h of healthy flights;
  * it is converted to INT8 (as in train_eval) and compared with its float version on the threshold-setting
    flights, because the INT8 model is what runs on the MCU.
Set A is not used to choose anything for the deployed model. Set C is reserved for one final run (../setC_preregistration.md).

Logs training time, epochs and validation loss for every size.
python -m scripts.learning_curve            (about 40 min on two cores; caches set A features in out/cache/)
"""
import json
import os
import pickle
import time

import numpy as np

from pmdu import detectors as D
from pmdu.features import extract
from pmdu.sim import FAULT_TYPES, simulate_flight
from scripts.holdout_eval import configs, onsets
from scripts.train_eval import OUT, WIN_S, load, tune_tau, CAL_ALLOW

SIZES = (50, 100, 200, 400)
CACHE = os.path.join(OUT, "cache", "holdout_A_features.npz")


def set_a_features():
    """Window features of held-out set A, computed once and cached (about 10 min)."""
    if os.path.exists(CACHE):
        c = np.load(CACHE, allow_pickle=True)
        return c["X"], c["fid"], list(c["meta"])
    from concurrent.futures import ProcessPoolExecutor
    cal = json.load(open(os.path.join(OUT, "calibration.json")))["s1000_6s"]
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(_features, configs("A"), [cal] * 398, chunksize=4))
    X = np.vstack([r[0] for r in res]).astype(np.float32)
    fid = np.concatenate([np.full(len(r[0]), i) for i, r in enumerate(res)])
    meta = np.array([r[1] for r in res], dtype=object)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, X=X, fid=fid, meta=meta)
    return X, fid, list(meta)


def _features(cfg, cal):
    d = simulate_flight(cfg)
    X, _, _ = extract(d, cal)
    return X, dict(d["meta"])


def per_flight(score, fid):
    return [score[fid == i] for i in np.unique(fid)]


def smooth_by_flight(v, fid):
    out = np.empty_like(v)
    for i in np.unique(fid):
        sel = fid == i
        out[sel] = D.smooth(v[sel])
    return out


def evaluate(score, tau, fid, meta):
    det, delays, nom_events, nom_episodes, nom_flights = 0, {c: [] for c in FAULT_TYPES}, 0, 0, 0
    for i, m in enumerate(meta):
        alarm = D.run_min(score[fid == i]) > tau
        ev = onsets(alarm)
        if m["fault"] is None:
            nom_events += len(ev); nom_episodes += len(D.episodes(alarm)); nom_flights += bool(len(ev))
        else:
            on = int(m["onset_s"] / WIN_S)
            a = next((j for j in ev if j >= on), None)
            if a is not None:
                det += 1
                delays[m["fault"]].append((a - on) * WIN_S)
    return dict(detected=det, healthy_false_alarm_events=nom_events, healthy_alarm_episodes=nom_episodes,
                healthy_flights_with_alarm=nom_flights,
                esc_oscillation_median_delay_s=round(float(np.median(delays["esc_oscillation"])), 2)
                if delays["esc_oscillation"] else None)


def main():
    import tensorflow as tf
    t_start = time.time()
    X, y, armed, fid, flights = load()
    split = np.array([f["split"] for f in flights])
    train_ids = np.array(sorted(np.flatnonzero(split == "train"), key=lambda i: flights[i]["seed"]))
    val_ids = np.flatnonzero(split == "val")
    va = np.isin(fid, val_ids)
    XA, fA, metaA = set_a_features()
    rules = pickle.load(open(os.path.join(OUT, "models", "physics_rules.pkl"), "rb"))
    pr = D.PhysicsRules(); pr.stats, pr.tau = rules["rules"], rules["tau"]
    r_val = smooth_by_flight(pr(X[va]), fid[va])
    r_A = smooth_by_flight(pr(XA), fA)
    rows = []
    for n in SIZES:
        t0 = time.time()
        ids = train_ids[:n]
        tr = np.isin(fid, ids)
        hours = float(tr.sum()) * WIN_S / 3600
        std = D.Standardizer().fit(X[tr])
        Z = std(X[tr]).astype(np.float32)
        Zv = std(X[va]).astype(np.float32)
        rng = np.random.default_rng(0)
        tf.keras.utils.set_random_seed(0)
        tf.config.experimental.enable_op_determinism()
        vi = rng.choice(len(Zv), min(100000, len(Zv)), replace=False)
        ae = D.build_autoencoder(Z.shape[1])
        Zp = Z[rng.permutation(len(Z))]
        h = ae.fit(Zp, Zp, validation_data=(Zv[vi], Zv[vi]), epochs=40, batch_size=512, verbose=0,
                   callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
        t_train = time.time() - t0
        s_val = smooth_by_flight(((Zv - ae.predict(Zv, batch_size=8192, verbose=0)) ** 2).mean(1), fid[va])
        tau_ae = tune_tau(per_flight(s_val, fid[va]), allow=CAL_ALLOW)
        tau_h = tune_tau(per_flight(np.maximum(r_val, s_val / tau_ae), fid[va]), allow=CAL_ALLOW)
        # INT8 version: same conversion as train_eval, then agreement with float on threshold-setting flights
        rep_idx = rng.choice(len(Z), 4000, replace=False)
        def rep():
            for i in rep_idx:
                yield [Z[i:i + 1]]
        conv = tf.lite.TFLiteConverter.from_keras_model(ae)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        path = os.path.join(OUT, "cache", f"lc_{n}.tflite")
        open(path, "wb").write(conv.convert())
        from scripts.export_mcu import ae_int8_scores
        s_q, _ = ae_int8_scores(path, Zv)
        s_val_raw = ((Zv - ae.predict(Zv, batch_size=8192, verbose=0)) ** 2).mean(1)
        tau_q = tune_tau(per_flight(smooth_by_flight(s_q, fid[va]), fid[va]), allow=CAL_ALLOW)
        int8 = dict(score_corr=round(float(np.corrcoef(s_q, s_val_raw)[0, 1]), 4),
                    tau_ratio_int8_to_float=round(float(tau_q / tau_ae), 3))
        ZA = std(XA).astype(np.float32)
        s_A = smooth_by_flight(((ZA - ae.predict(ZA, batch_size=8192, verbose=0)) ** 2).mean(1), fA)
        row = dict(train_flights=int(n), train_hours=round(hours, 2), train_windows=int(tr.sum()),
                   train_time_s=round(t_train, 1), epochs=len(h.history["loss"]),
                   best_val_loss=round(float(min(h.history["val_loss"])), 5),
                   tau_ae=round(float(tau_ae), 5), tau_hybrid=round(float(tau_h), 5), int8_vs_float=int8,
                   autoencoder=evaluate(s_A, tau_ae, fA, metaA),
                   hybrid=evaluate(np.maximum(r_A, s_A / tau_ae), tau_h, fA, metaA))
        rows.append(row)
        print(json.dumps(row))
    report = dict(synthetic=True, evaluated_on="held-out set A (98 faulty flights, 30 h healthy)",
                  rules="fixed, fitted on all training flights", threshold_flights=int(len(val_ids)),
                  total_s=round(time.time() - t_start, 1), rows=rows)
    json.dump(report, open(os.path.join(OUT, "analysis", "learning_curve.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
