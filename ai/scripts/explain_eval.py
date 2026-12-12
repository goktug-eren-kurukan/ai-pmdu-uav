"""End-to-end explanation accuracy (protocol v3).

On every S1000 test fault flight, take the windows where the deployed hybrid alarm is active after onset
(hybrid score above tau_hybrid for 3 consecutive windows) and check the sub-system the explanation names:
  * ae_only      : group with the largest autoencoder error
  * ae_branchfix : D.explain  - AE group, ESC branch taken from the rules when the AE names an ESC group
  * driver       : D.explain_driver - the branch that drives the hybrid score explains it
                   (top rule's sub-system if the rules are the larger term, otherwise ae_branchfix)
A window is correct only if the named group is the faulty one; for ESC faults it must also be the faulty branch
(ESC A or ESC B). Two views: all active alarm windows, and the FIRST window of the first alarm event after onset
(what the operator sees when the warning appears; one sample per detected flight).
Results go to out/analysis/explanation_end_to_end.json.

python -m scripts.explain_eval
"""
import json, os, pickle, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from pmdu import detectors as D
from scripts.train_eval import load, OUT, WIN_S, FAULT_TYPES

TARGET = {"cell_resistance_rise": {"battery"}, "payload_overcurrent": {"camera rail"},
          "rail_degradation": {"FC rail"}, "connector_intermittent": {"battery", "pack current"},
          "sensor_drift": {"pack current"}}


def main():
    import tensorflow as tf
    X, y, armed, fid, flights = load()
    sc = dict(np.load(os.path.join(OUT, "scores.npz")))
    rules = pickle.load(open(os.path.join(OUT, "models", "physics_rules.pkl"), "rb"))
    pr = D.PhysicsRules(); pr.stats = rules["rules"]; pr.tau = rules["tau"]
    dep = json.load(open(os.path.join(OUT, "models", "deploy_params.json")))
    mu, sd, t_ae, t_h = np.array(dep["mu"]), np.array(dep["sd"]), dep["tau"], dep["tau_hybrid"]
    ae = tf.keras.models.load_model(os.path.join(OUT, "models", "pmdu_ae.keras"))
    groups = [g for g in D.GROUPS if g != "context"]

    res = {m: {} for m in ("ae_only", "ae_branchfix", "driver")}
    first = {m: {} for m in res}
    for c in FAULT_TYPES:
        ok = {m: 0 for m in res}; n = 0
        f_ok = {m: 0 for m in res}; f_n = 0
        for i, f in enumerate(flights):
            if f["split"] != "test" or f["preset"] != "s1000_6s" or f["fault"] != c:
                continue
            sel = np.flatnonzero(fid == i)
            on = int(f["onset_s"] / WIN_S)
            h = sc["hybrid_rules_ae"][sel]
            act = np.zeros(len(sel), bool)
            act[2:] = D.run_min(h, 3)[2:] > t_h          # persisted alarm, aligned to the window that completes it
            act[:on] = False
            w = sel[act]
            if not len(w):
                continue
            Z = np.clip((X[w] - mu) / sd, -D.Z_CLIP, D.Z_CLIP)
            ge = D.group_errors(Z, ae.predict(Z, batch_size=4096, verbose=0))
            top = np.argmax(np.vstack([ge[g] for g in groups]), 0)
            rn = pr.normalized(X[w])
            fixed = D.explain(top, rn, groups)
            drv = D.explain_driver(top, rn, groups, sc["physics_rules"][w], sc["autoencoder"][w] / t_ae)
            want = {"ESC " + f["branch"]} if f["branch"] else TARGET[c]
            wi = [groups.index(g) for g in want]
            ok["ae_only"] += int(np.isin(top, wi).sum())
            ok["ae_branchfix"] += int(np.isin(fixed, wi).sum())
            ok["driver"] += int(np.isin(drv, wi).sum())
            n += len(w)
            # first window of the first alarm event that starts after onset (w is in time order)
            a0 = D.first_new_alarm(h, t_h, start=on)
            if a0 is not None:
                j = int(np.searchsorted(w, sel[a0]))
                if j < len(w) and w[j] == sel[a0]:
                    f_n += 1
                    for m, v in (("ae_only", top), ("ae_branchfix", fixed), ("driver", drv)):
                        f_ok[m] += int(v[j] in wi)
        for m in res:
            res[m][c] = dict(correct=ok[m], windows=n, share=ok[m] / max(n, 1))
            first[m][c] = dict(correct=f_ok[m], flights=f_n, share=f_ok[m] / max(f_n, 1))
    for m in res:
        tot = sum(v["windows"] for v in res[m].values())
        res[m]["all"] = dict(correct=sum(v["correct"] for k, v in res[m].items()), windows=tot,
                             share=sum(v["correct"] for k, v in res[m].items()) / max(tot, 1))
    for m in first:
        tot = sum(v["flights"] for v in first[m].values())
        first[m]["all"] = dict(correct=sum(v["correct"] for v in first[m].values()), flights=tot,
                               share=sum(v["correct"] for v in first[m].values()) / max(tot, 1))
    res["first_alarm"] = first
    res["definition"] = __doc__.strip().split("\n\n")[1]
    os.makedirs(os.path.join(OUT, "analysis"), exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "analysis", "explanation_end_to_end.json"), "w"), indent=1)
    for m in ("ae_only", "ae_branchfix", "driver"):
        print(f"{m:13s}", "  ".join(f"{c[:10]} {v['share']:.3f}" for c, v in res[m].items()))
        print(f"{'  first':13s}", "  ".join(f"{c[:10]} {v['correct']}/{v['flights']}" for c, v in first[m].items()))


if __name__ == "__main__":
    main()
