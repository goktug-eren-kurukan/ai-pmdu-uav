"""Robustness: train the autoencoder with 5 seeds, report mean ± std of AE and hybrid results."""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from pmdu import detectors as D
from scripts.train_eval import load, tune_tau, CAL_ALLOW, evaluate, OUT


def main():
    import tensorflow as tf
    X, y, armed, fid, flights = load()
    split = np.array([f["split"] for f in flights])
    S = lambda n: np.flatnonzero(split == n)
    tr, va = np.isin(fid, S("train")), np.isin(fid, S("val"))
    std = D.Standardizer().fit(X[tr]); Z = std(X).astype(np.float32)
    pr = D.PhysicsRules().fit(X[tr]).tune(X[va], fid[va], allow=CAL_ALLOW)

    def smooth_all(v):
        out = np.empty_like(v)
        for f in np.unique(fid):
            sel = fid == f; out[sel] = D.smooth(v[sel])
        return out
    s_rules = smooth_all(pr(X))
    rows = []
    for seed in range(5):
        rng = np.random.default_rng(seed); tf.random.set_seed(seed)
        ti = rng.choice(np.flatnonzero(tr), 150000, replace=False)
        vi = rng.choice(np.flatnonzero(va), 30000, replace=False)
        ae = D.build_autoencoder(Z.shape[1])
        ae.fit(Z[ti], Z[ti], validation_data=(Z[vi], Z[vi]), epochs=40, batch_size=512, verbose=0,
               callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
        s = smooth_all(((Z - ae.predict(Z, batch_size=8192, verbose=0)) ** 2).mean(1))
        t_ae = tune_tau([s[fid == f] for f in S("val")], allow=CAL_ALLOW)
        r_ae = evaluate("ae", s, fid, flights, S("test"), t_ae)
        h = np.maximum(s_rules, s / t_ae)
        r_h = evaluate("hy", h, fid, flights, S("test"), tune_tau([h[fid == f] for f in S("val")], allow=CAL_ALLOW))
        osc = lambda r: r["per_class"]["esc_oscillation"]["median_delay_s"]
        rows.append(dict(seed=seed, ae_det=r_ae["detection_rate"], ae_fa10h=r_ae["false_alarms_per_10h"], ae_nominal_fa_events=r_ae["nominal_false_alarm_events"], hy_nominal_fa_events=r_h["nominal_false_alarm_events"],
                         hy_det=r_h["detection_rate"], hy_fa10h=r_h["false_alarms_per_10h"],
                         ae_osc_delay=osc(r_ae), hy_osc_delay=osc(r_h)))
        print(rows[-1], flush=True)
    keys = [k for k in rows[0] if k != "seed"]
    summ = {k: dict(mean=float(np.mean([r[k] for r in rows if r[k] is not None])),
                    std=float(np.std([r[k] for r in rows if r[k] is not None]))) for k in keys}
    json.dump(dict(protocol="v3 (nominal-flight false alarms, detection = alarm event starting at or after onset)", rows=rows, summary=summ), open(os.path.join(OUT, "seeds.json"), "w"), indent=1)
    print(summ)


if __name__ == "__main__":
    main()
