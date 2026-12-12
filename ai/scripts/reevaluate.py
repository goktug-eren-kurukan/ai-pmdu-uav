"""Protocol v3 re-evaluation WITHOUT retraining the autoencoder (the INT8 model and its ST report stay valid).

python -m scripts.reevaluate
  - physics rules refitted with a scale floor (voltage-dip count) and re-tuned on validation
  - hybrid re-tuned with the existing autoencoder scores
  - every detector evaluated with the corrected protocol (train_eval.evaluate):
      primary false-alarm rate on fully nominal test flights only, pre-onset alarms reported separately,
      detection = an alarm event that starts at or after onset, 95 % upper bound when zero events
  - paired comparisons: hybrid vs rules and hybrid vs sag-compensated thresholds (the ER-6 reference)
Writes out/results.json (old one kept as results_v2.json), out/scores.npz, out/models/physics_rules.pkl, deploy_params.json.
"""
import json, os, pickle, shutil, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pmdu import detectors as D
from pmdu.sim import FAULT_TYPES
from scripts.train_eval import load, tune_tau, evaluate, auroc

OUT = os.path.join(ROOT, "out"); MOD = os.path.join(OUT, "models")


def paired(rec_a, rec_b):
    """Per-flight comparison of two detectors on the same faulty flights (records are in the same flight order)."""
    c = dict(a_earlier=0, b_earlier=0, tie=0, only_a=0, only_b=0, neither=0, gains=[])
    for ra, rb in zip(rec_a, rec_b):
        assert ra.get("seed") == rb.get("seed")
        if ra["detected"] and rb["detected"]:
            g = rb["delay_s"] - ra["delay_s"]
            c["gains"].append(round(g, 2))
            c["a_earlier" if g > 0.05 else "b_earlier" if g < -0.05 else "tie"] += 1
        elif ra["detected"]:
            c["only_a"] += 1
        elif rb["detected"]:
            c["only_b"] += 1
        else:
            c["neither"] += 1
    c["median_gain_s"] = float(np.median(c["gains"])) if c["gains"] else None
    return c


def main():
    old = os.path.join(OUT, "results.json")
    if not os.path.exists(os.path.join(OUT, "results_v2.json")):
        shutil.copy(old, os.path.join(OUT, "results_v2.json"))
    prev = json.load(open(old))
    X, y, armed, fid, flights = load()
    split = np.array([f["split"] for f in flights])
    S = lambda n: np.flatnonzero(split == n)
    tr, va, te = np.isin(fid, S("train")), np.isin(fid, S("val")), np.isin(fid, S("test"))
    sc = dict(np.load(os.path.join(OUT, "scores.npz")))

    pr = D.PhysicsRules().fit(X[tr]).tune(X[va], fid[va])
    raw_rules = pr(X)
    sm_rules = np.empty_like(raw_rules)
    for f in np.unique(fid):
        sel = fid == f
        sm_rules[sel] = D.smooth(raw_rules[sel])
    sc["physics_rules"] = sm_rules.astype(np.float32)
    val_ids = S("val")
    tau_ae = tune_tau([sc["autoencoder"][fid == f] for f in val_ids])
    sc["hybrid_rules_ae"] = np.maximum(sc["physics_rules"], sc["autoencoder"] / tau_ae).astype(np.float32)

    res = {}
    for k in ("fixed_thresholds", "sag_compensated", "physics_rules", "zscore_max", "isolation_forest",
              "autoencoder", "hybrid_rules_ae"):
        v = sc[k]
        tau = 0.5 if k in ("fixed_thresholds", "sag_compensated") else tune_tau([v[fid == f] for f in val_ids])
        res[k] = evaluate(k, v, fid, flights, S("test"), tau)
        res[k]["calibration"] = "preset limits (not tuned on validation)" if tau == 0.5 else "validation-tuned"
        res[k]["window_auroc"] = prev.get(k, {}).get("window_auroc")
        r = res[k]
        print(f"{k:18s} det {r['detected']}/{r['n_faulty']}  nominal FA {r['nominal_false_alarm_events']} in "
              f"{r['nominal_hours']:.2f} h  pre-onset FA {r['preonset_false_alarm_events']} in {r['preonset_hours']:.2f} h  "
              f"tau {r['tau']:.3f}")
    # keep the AE explanation number from training (first-5-window definition) and the INT8 / portability blocks
    for k in ("int8", "portability"):
        if k in prev:
            res[k] = prev[k]
    res["autoencoder"]["explanation_accuracy_first5"] = prev["autoencoder"].get("explanation_accuracy")

    pairs = {}
    for f in FAULT_TYPES:
        pairs[f] = dict(vs_rules=paired(res["hybrid_rules_ae"]["_recs"][f], res["physics_rules"]["_recs"][f]),
                        vs_sag_compensated=paired(res["hybrid_rules_ae"]["_recs"][f], res["sag_compensated"]["_recs"][f]))
    res["paired_hybrid"] = pairs
    # ER-6 clause 3: warn earlier than sag-compensated thresholds in >= 80 % of progressive faults (all 7 classes ramp)
    tot = sum(len(res["hybrid_rules_ae"]["_recs"][f]) for f in FAULT_TYPES)
    strict = sum(p["vs_sag_compensated"]["a_earlier"] for p in pairs.values())
    lenient = strict + sum(p["vs_sag_compensated"]["only_a"] for p in pairs.values())
    res["er6_earlier_than_sag"] = dict(n_progressive=tot, both_detected_hybrid_first=strict,
                                       share_strict=strict / tot, plus_only_hybrid=lenient, share_lenient=lenient / tot)
    res["protocol"] = "v3: nominal-only FA rate; pre-onset FA separate; detection = alarm event starting at/after onset"

    clean = {k: ({kk: vv for kk, vv in v.items() if kk != "_recs"} if isinstance(v, dict) else v) for k, v in res.items()}
    clean["_details"] = {k: res[k]["_recs"] for k in ("autoencoder", "physics_rules", "hybrid_rules_ae", "sag_compensated")}
    json.dump(clean, open(old, "w"), indent=1, default=float)
    np.savez_compressed(os.path.join(OUT, "scores.npz"), **sc)
    pickle.dump(dict(rules=pr.stats, tau=pr.tau), open(os.path.join(MOD, "physics_rules.pkl"), "wb"))
    dep = json.load(open(os.path.join(MOD, "deploy_params.json")))
    dep["tau"] = float(res["autoencoder"]["tau"]); dep["tau_hybrid"] = float(res["hybrid_rules_ae"]["tau"])
    json.dump(dep, open(os.path.join(MOD, "deploy_params.json"), "w"), indent=1)
    print("hybrid vs rules, ESC oscillation:", {k: v for k, v in pairs["esc_oscillation"]["vs_rules"].items() if k != "gains"})
    print("ER-6 vs sag-compensated:", res["er6_earlier_than_sag"])
    print("rule 'voltage dips' scale now", pr.stats["voltage dips"][1], "tau", pr.tau["voltage dips"])


if __name__ == "__main__":
    main()
