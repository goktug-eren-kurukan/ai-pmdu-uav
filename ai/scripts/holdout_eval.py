"""Held-out evaluation of the frozen detector on flights that no method was tuned on.

The seed ranges below were fixed before any of these flights were simulated. Re-running with the same code gives
the same numbers. Sets A and B have since been used: set A prompted the v1.3 recalibration, set B was evaluated
twice (with a 40 h autoencoder, then with the kept v1.2 one), and the v1.3.1 episode count was defined after both.
Set C is the only set whose result has not influenced any choice; it is run once (see ../setC_preregistration.md).

  set A  faulty 70000-70097, healthy 71000-71299  (first used to check v1.2.0)
  set B  faulty 82000-82097, healthy 83000-83299  (final check of v1.3; evaluated twice, see above)
  set C  faulty 84000-84097, healthy 85000-85299  (fixed in v1.3.1 before simulation; to be run once, on the frozen DDR release)
  each   14 faulty flights per class, 300-420 s, random onset, ramp and severity;
         300 healthy flights x 360 s = 30.0 h (the healthy duration named in ER-6)

Every flight is run through two implementations:
  * the float Python reference (FrozenModel) for all detectors, including the two preset baselines;
  * the INT8 C reference (firmware_ref, the code meant for the MCU) for the deployed alarm and source label.

Protocol v3.1: a false alarm is an alarm episode on a fully nominal flight. An episode is a rising edge of the
board's latched alarm flag (pmdu_result_t.latched): the raw alarm plus 10 s after it drops, so a re-trigger within
10 s of the end of an alarm is the same episode. This is what the flight controller and the display receive.
Raw alarm events are reported too. Episodes before the onset of a faulty flight are reported separately. A fault
counts as detected by the first episode that starts at or after onset (an episode already running at onset does
not count); "airborne" detection also requires that episode to start before touchdown.
All flights are simulated. These numbers say nothing on their own about a physical board.

python -m scripts.holdout_eval --set A|B|C --out NAME --release LABEL [--workers 2]
python -m scripts.holdout_eval --summary-only --from OLD.json --out NEW.json --release LABEL
"""
import argparse
import atexit
import hashlib
import json
import platform
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import beta, chi2

from pmdu import detectors as D
from pmdu.features import extract
from pmdu.sim import FAULT_TYPES, FlightConfig, simulate_flight
from scripts import c_replay
from scripts.flight_replay import GROUPS, OUT, FrozenModel
from scripts.explain_eval import TARGET
from scripts.train_eval import WIN_S

SETS = {"A": (range(70000, 70098), range(71000, 71300)),
        "B": (range(82000, 82098), range(83000, 83300)),
        "C": (range(84000, 84098), range(85000, 85300))}
FAULTY_SEEDS, NOMINAL_SEEDS = SETS["A"]
NOMINAL_DURATION_S = 360.0
FLOAT_METHODS = ("fixed_thresholds", "sag_compensated", "physics_rules", "autoencoder", "hybrid_rules_ae")
UNKNOWN = -1                      # PMDU_UNKNOWN in pmdu_ai.h
C_ALARM, C_GROUP, C_LATCHED = 36, 37, 49   # column index of raw alarm, top_group and latched flag in the C replay


def configs(which="A"):
    faulty, nominal = SETS[which]
    rng = np.random.default_rng(7)
    for i, seed in enumerate(faulty):
        yield FlightConfig(seed=seed, fault=FAULT_TYPES[i % len(FAULT_TYPES)],
                           duration_s=float(rng.uniform(300, 420)))
    for seed in nominal:
        yield FlightConfig(seed=seed, duration_s=NOMINAL_DURATION_S)


_model, _exe = None, None


def _init():
    global _model, _exe
    _model = FrozenModel()
    folder = tempfile.mkdtemp(prefix="pmdu_holdout_")
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    _exe = c_replay.build(folder)


def onsets(active):
    """Start index of every alarm event in a boolean alarm-flag series."""
    active = np.asarray(active, bool)
    return np.flatnonzero(active & ~np.r_[False, active[:-1]])


def run_flight(cfg):
    data = simulate_flight(cfg)
    meta = data["meta"]
    p = _model.predict(data)
    X, _, _ = extract(data, _model.cal)
    scores = dict(p.scores, sag_compensated=D.sag_compensated(X))
    tau = dict(_model.tau, sag_compensated=0.5)
    flags = {k: D.run_min(scores[k]) > tau[k] for k in FLOAT_METHODS}
    C = c_replay.run(_exe, data)
    flags["int8_c"] = C[:, C_ALARM] > 0
    latched_c = C[:, C_LATCHED] > 0
    if not np.array_equal(latched_c, D.latch(flags["int8_c"])):
        raise RuntimeError(f"seed {cfg.seed}: C latch differs from the Python definition")
    n = len(C)
    on = None if meta["fault"] is None else int(meta["onset_s"] / WIN_S)
    rec = dict(seed=cfg.seed, fault=meta["fault"], branch=meta["branch"], windows=n,
               onset=on, touchdown=int(round(meta["land_t"] / WIN_S)), events={k: onsets(v).tolist() for k, v in flags.items()},
               episodes={k: D.episodes(v).tolist() for k, v in flags.items()})
    if on is not None:
        want = [GROUPS.index("ESC " + meta["branch"])] if meta["branch"] else \
            [GROUPS.index(g) for g in TARGET[meta["fault"]]]
        first = next((i for i in rec["episodes"]["int8_c"] if i >= on), None)
        if first is not None:
            stop = np.flatnonzero(~flags["int8_c"][first:])
            labels = C[first:first + (stop[0] if stop.size else n), C_GROUP].astype(int)
            ok = np.isin(labels, want)
            hits = np.flatnonzero(ok)
            rec["source"] = dict(first=("correct" if ok[0] else "uncertain" if labels[0] == UNKNOWN else "wrong"),
                                 after_1s=None if len(labels) <= 10 else
                                 ("correct" if ok[10] else "uncertain" if labels[10] == UNKNOWN else "wrong"),
                                 first_correct_s=round(float(hits[0]) * WIN_S, 1) if hits.size else None,
                                 windows=len(labels), correct=int(ok.sum()),
                                 uncertain=int(np.count_nonzero(labels == UNKNOWN)))
    return rec


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 4), round(c + h, 4)]


def rate_interval(events, hours):
    """Exact two-sided 95 % Poisson interval for events per 10 h, and the one-sided 95 % upper bound."""
    lo = 0.0 if events == 0 else chi2.ppf(0.025, 2 * events) / 2
    hi = chi2.ppf(0.975, 2 * (events + 1)) / 2
    upper = chi2.ppf(0.95, 2 * (events + 1)) / 2
    k = 10 / hours
    return dict(per_10h=round(events * k, 3), ci95=[round(lo * k, 3), round(hi * k, 3)],
                upper95_one_sided=round(upper * k, 3))


def touchdown(r):
    """Window index of touchdown (records written before v1.3.2 lack it: landing is 10 s before the end)."""
    return r.get("touchdown", r["windows"] - 100)


def _median(v):
    return float(np.median(v)) if len(v) else None


FROZEN = ("out/models/deploy_params.json", "out/models/physics_rules.pkl", "out/models/pmdu_ae.keras",
          "out/models/pmdu_ae_int8.tflite", "out/results.json", "out/calibration.json", "out/mcu_check.json",
          "firmware_ref/pmdu_model_data.h", "firmware_ref/pmdu_ai.c", "firmware_ref/pmdu_ai.h",
          "pmdu/sim.py", "pmdu/features.py", "pmdu/detectors.py", "scripts/holdout_eval.py",
          "scripts/flight_replay.py", "scripts/c_replay.py")


def provenance():
    """What exactly was run: file hashes of the frozen model and code, git state and tool versions."""
    root = OUT.parent

    def run(*cmd):
        try:
            return subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    cc = c_replay.compiler()
    return dict(
        sha256={f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in FROZEN if (root / f).exists()},
        git_commit=run("git", "rev-parse", "HEAD"), git_dirty=bool(run("git", "status", "--porcelain")),
        python=platform.python_version(), numpy=np.__version__, scipy=__import__("scipy").__version__,
        compiler=(run(*cc, "--version") or "").split("\n")[0] if cc else None)


def summarize(recs):
    faulty = [r for r in recs if r["fault"]]
    nominal = [r for r in recs if not r["fault"]]
    nom_h = sum(r["windows"] for r in nominal) * WIN_S / 3600
    pre_h = sum(r["onset"] for r in faulty) * WIN_S / 3600
    out = dict(nominal_flights=len(nominal), nominal_hours=round(nom_h, 3),
               faulty_flights=len(faulty), preonset_hours=round(pre_h, 3), detectors={})
    first_det = {}
    for k in FLOAT_METHODS + ("int8_c",):
        det, air = {}, 0
        for r in faulty:
            a = next((i for i in r["episodes"][k] if i >= r["onset"]), None)
            det[r["seed"]] = None if a is None else (a - r["onset"]) * WIN_S
            air += a is not None and a < touchdown(r)
        first_det[k] = det
        n_det = sum(v is not None for v in det.values())
        nom_raw = sum(len(r["events"][k]) for r in nominal)
        nom_ep = sum(len(r["episodes"][k]) for r in nominal)
        pre_ep = sum(sum(i < r["onset"] for i in r["episodes"][k]) for r in faulty)
        per_class = {}
        for c in FAULT_TYPES:
            ds = [det[r["seed"]] for r in faulty if r["fault"] == c]
            got = [d for d in ds if d is not None]
            per_class[c] = dict(detected=len(got), flights=len(ds),
                                median_delay_s=round(float(np.median(got)), 2) if got else None)
        out["detectors"][k] = dict(
            detected=n_det, detection_rate=round(n_det / len(faulty), 4), detection_ci95=wilson(n_det, len(faulty)),
            detected_airborne=air, detected_airborne_ci95=wilson(air, len(faulty)),
            nominal_false_alarm_episodes=nom_ep,
            nominal_flights_with_alarm=sum(bool(r["events"][k]) for r in nominal),
            false_alarms=rate_interval(nom_ep, nom_h),
            nominal_raw_alarm_events=nom_raw, raw_alarm_events=rate_interval(nom_raw, nom_h),
            preonset_episodes=pre_ep, per_class=per_class)
    # ER-6 clause 3: earlier than sag-compensated thresholds on progressive faults (all seven classes ramp in)
    for k in ("hybrid_rules_ae", "int8_c"):
        h, s = first_det[k], first_det["sag_compensated"]
        both = [x for x in h if h[x] is not None and s[x] is not None]
        earlier = sum(h[x] < s[x] for x in both)
        only = sum(h[x] is not None and s[x] is None for x in h)
        out["detectors"][k]["earlier_than_sag"] = dict(
            both_detected=len(both), earlier_when_both=earlier, later_when_both=sum(h[x] > s[x] for x in both),
            only_this_detected=only,
            earlier_share_when_both=round(earlier / len(both), 4) if both else None,
            strict_share=round(earlier / len(faulty), 4),
            including_misses_share=round((earlier + only) / len(faulty), 4))
    src = [r["source"] for r in faulty if "source" in r]
    out["int8_c_source"] = {
        "first_label": {v: sum(s["first"] == v for s in src) for v in ("correct", "uncertain", "wrong")},
        "after_1s": {v: sum(s["after_1s"] == v for s in src) for v in ("correct", "uncertain", "wrong")},
        "ever_correct_in_first_event": sum(s["first_correct_s"] is not None for s in src),
        "median_time_to_correct_s": _median([s["first_correct_s"] for s in src if s["first_correct_s"] is not None]),
        "correct_windows": sum(s["correct"] for s in src), "uncertain_windows": sum(s["uncertain"] for s in src),
        "windows": sum(s["windows"] for s in src),
        "by_class": {c: {v: sum(r["source"]["first"] == v for r in faulty if r["fault"] == c and "source" in r)
                         for v in ("correct", "uncertain", "wrong")} for c in FAULT_TYPES}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--set", choices=sorted(SETS))
    ap.add_argument("--out", required=True, help="new file name in out/analysis (never overwritten)")
    ap.add_argument("--release", required=True, help="release label written into the report")
    ap.add_argument("--summary-only", action="store_true",
                    help="recompute the summary of an earlier run (--from) with the current code")
    ap.add_argument("--from", dest="src", help="earlier result file in out/analysis, for --summary-only")
    args = ap.parse_args()
    dest = OUT / "analysis" / args.out
    if dest.exists():
        raise SystemExit(f"{dest} exists; results are never overwritten. Choose a new --out.")
    prov = provenance()
    if args.summary_only:
        if not args.src:
            raise SystemExit("--summary-only needs --from")
        old = json.loads((OUT / "analysis" / args.src).read_text(encoding="utf-8"))
        recs, which = old["flights"], old["set"]
        prov.update(summary_recomputed_from=args.src, flights_run_by=old.get("frozen_release"))
    else:
        if not args.set:
            raise SystemExit("--set is required")
        which = args.set
        if which == "C" and any((OUT / "analysis").glob("holdout_*setC*.json")):
            raise SystemExit("Set C has already been run. It is run once; use a new set for any later version.")
        cfgs = list(configs(which))
        with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
            recs = list(ex.map(run_flight, cfgs, chunksize=4))
    faulty, nominal = SETS[which]
    report = dict(synthetic=True, frozen_release=args.release, set=which,
                  faulty_seeds=[faulty.start, faulty.stop - 1],
                  nominal_seeds=[nominal.start, nominal.stop - 1],
                  protocol=next(p for p in __doc__.split("\n\n") if p.startswith("Protocol")).replace("\n", " "),
                  provenance=prov, flights=recs)
    # write the flight records first, so a failing summary never loses a run
    dest.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    report = {**{k: v for k, v in report.items() if k != "flights"}, **summarize(recs), "flights": recs}
    dest.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    for k, v in report["detectors"].items():
        print(f"{k:18s} det {v['detected']}/{report['faulty_flights']} (airborne {v['detected_airborne']})"
              f"  nominal FA episodes {v['nominal_false_alarm_episodes']} ({v['false_alarms']['per_10h']}/10h,"
              f" CI {v['false_alarms']['ci95']}), raw {v['nominal_raw_alarm_events']}  pre {v['preonset_episodes']}")
    print("source", report["int8_c_source"]["first_label"], report["int8_c_source"]["after_1s"])


if __name__ == "__main__":
    main()
