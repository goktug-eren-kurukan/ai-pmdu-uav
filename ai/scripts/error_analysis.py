"""Error analysis of the held-out sets: every flight where v1.3.2 did not behave as intended, plus reference flights.

Reads the saved held-out results (out/analysis/holdout_v1_3_2_set{A,B,C}.json), picks
  * problem flights: missed fault, first warning only after touchdown, wrong or uncertain source at the first
    warning, alarm episode before fault onset, and alarm episodes on healthy flights;
  * one reference flight per fault class from set C (detected before touchdown, right source, delay closest to the
    class median) and one healthy set-C flight,
replays each with the INT8 C reference and writes out/analysis/error_analysis.json for the error-analysis page.
It also collects the context the patterns need: ambient temperature of all 900 healthy flights, severity of all
sensor-drift flights and ESC branch of all ESC-oscillation flights. Nothing is evaluated or tuned here: every
replay is checked against the saved alarm onsets and episodes, and nothing feeds back into the model.

python -m scripts.error_analysis   (about 2 min on two cores)
"""
import json
import tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pmdu import detectors as D
from pmdu.sim import simulate_flight, FlightConfig
from pmdu.features import FEATURE_NAMES
from scripts import c_replay
from scripts.explain_eval import TARGET
from scripts.flight_replay import GROUPS
from scripts.holdout_eval import configs, onsets, OUT, WIN_S, C_ALARM, C_GROUP, C_LATCHED

SETS = ("A", "B", "C")
F = {n: i for i, n in enumerate(FEATURE_NAMES)}
C_TOP_RULE = 38
BLOCK = 5                                   # 10 Hz windows -> 2 Hz points (max for scores, mean for signals)


def problems(rec):
    """Problem tags of one saved flight record (INT8 C reference)."""
    ep, tags = rec["episodes"]["int8_c"], []
    if rec["fault"]:
        on, td = rec["onset"], rec.get("touchdown", rec["windows"] - 100)
        first = next((i for i in ep if i >= on), None)
        if first is None:
            tags.append("missed")
        elif first >= td:
            tags.append("after touchdown")
        if any(i < on for i in ep):
            tags.append("before onset")
        src = (rec.get("source") or {}).get("first")
        if src and src != "correct":
            tags.append("source " + src)
    elif ep:
        tags.append("false alarm")
    return tags


def pick():
    chosen = []
    for s in SETS:
        recs = json.loads((OUT / "analysis" / f"holdout_v1_3_2_set{s}.json").read_text())["flights"]
        for r in recs:
            t = problems(r)
            if t:
                chosen.append((s, r, t))
        if s == "C":
            for cls in dict.fromkeys(r["fault"] for r in recs if r["fault"]):
                good = []
                for r in recs:
                    if r["fault"] != cls or problems(r):
                        continue
                    first = next(i for i in r["episodes"]["int8_c"] if i >= r["onset"])
                    good.append(((first - r["onset"]) * WIN_S, r))
                med = np.median([d for d, _ in good])
                chosen.append((s, min(good, key=lambda g: abs(g[0] - med))[1], ["reference"]))
            chosen.append((s, next(r for r in recs if not r["fault"] and not r["episodes"]["int8_c"]), ["reference"]))
    return chosen


_exe, _tau = None, None


def _init():
    global _exe, _tau
    _exe = c_replay.build(tempfile.mkdtemp(prefix="pmdu_err_"))
    res = json.loads((OUT / "results.json").read_text())
    mcu = json.loads((OUT / "mcu_check.json").read_text())
    _tau = (res["physics_rules"]["tau"], mcu["tau_ae_int8"], mcu["tau_hybrid_int8"])


def _runs(values, active):
    """[start, end, value] runs of `values` over the windows where `active` is set (end exclusive)."""
    out, k, n = [], 0, len(values)
    while k < n:
        if not active[k]:
            k += 1
            continue
        j = k
        while j < n and active[j] and values[j] == values[k]:
            j += 1
        out.append([k, j, int(values[k])])
        k = j
    return out


def replay(job):
    which, seed, saved, tags = job
    cfg = next(c for c in configs(which) if c.seed == seed)
    data = simulate_flight(cfg)
    C = c_replay.run(_exe, data)
    alarm, latched = C[:, C_ALARM] > 0, C[:, C_LATCHED] > 0
    if onsets(alarm).tolist() != saved["events"]["int8_c"] or D.episodes(alarm).tolist() != saved["episodes"]["int8_c"]:
        raise RuntimeError(f"seed {seed}: replay does not match the saved held-out record")
    n = len(C) // BLOCK * BLOCK

    def pooled(x, how):
        x = np.asarray(x[:n], float).reshape(-1, BLOCK)
        return np.round(x.max(1) if how == "max" else x.mean(1), 3).tolist()
    tr, ta, th = _tau
    meta = data["meta"]
    return dict(
        set=which, seed=seed, fault=meta["fault"], branch=meta["branch"], tags=tags,
        severity=None if meta.get("severity") is None else round(float(meta["severity"]), 2),
        ramp_s=None if meta.get("ramp_s") is None else round(float(meta["ramp_s"]), 1),
        ambient_c=round(float(meta["t_amb"]), 1), pack_ah=round(float(meta["cap_ah"]), 1),
        mass_kg=round(float(meta["mass_kg"]), 1),
        onset_s=None if saved["onset"] is None else round(saved["onset"] * WIN_S, 1),
        touchdown_s=round(meta["land_t"], 1), duration_s=round(len(C) * WIN_S, 1),
        source=saved.get("source"),
        dt=BLOCK * WIN_S,
        rules=pooled(C[:, 32] / tr, "max"), ae=pooled(C[:, 33] / ta, "max"), hybrid=pooled(C[:, 34] / th, "max"),
        v_cell=pooled(C[:, F["v_cell_mean"]], "mean"), i_pack=pooled(C[:, F["i_pack_mean"]], "mean"),
        i_esc_a=pooled(C[:, F["ia_mean"]], "mean"), i_esc_b=pooled(C[:, F["ib_mean"]], "mean"),
        alarm=[r[:2] for r in _runs(alarm.astype(int), alarm)],
        episodes=[r[:2] for r in _runs(latched.astype(int), latched)],
        source_runs=_runs(C[:, C_GROUP].astype(int), alarm),
        rule_runs=_runs(C[:, C_TOP_RULE].astype(int), alarm))


def _ambient(seed):
    # ambient temperature is drawn before anything that depends on flight length, so a short flight gives it
    return seed, float(simulate_flight(FlightConfig(seed=seed, duration_s=30.0))["meta"]["t_amb"])


def _severity(job):
    which, seed = job
    return seed, float(simulate_flight(next(c for c in configs(which) if c.seed == seed))["meta"]["severity"])


def context(ex):
    recs = {s: json.loads((OUT / "analysis" / f"holdout_v1_3_2_set{s}.json").read_text())["flights"] for s in SETS}
    healthy = [(s, r) for s in SETS for r in recs[s] if not r["fault"]]
    amb = dict(ex.map(_ambient, [r["seed"] for _, r in healthy], chunksize=20))
    drift = [(s, r) for s in SETS for r in recs[s] if r["fault"] == "sensor_drift"]
    sev = dict(ex.map(_severity, [(s, r["seed"]) for s, r in drift]))

    def airborne(r):
        first = next((i for i in r["episodes"]["int8_c"] if i >= r["onset"]), None)
        return first is not None and first < r.get("touchdown", r["windows"] - 100)
    osc = [r for s in SETS for r in recs[s] if r["fault"] == "esc_oscillation"]
    return dict(
        healthy=[dict(set=s, seed=r["seed"], ambient_c=round(amb[r["seed"]], 2),
                      episodes=len(r["episodes"]["int8_c"])) for s, r in healthy],
        sensor_drift=[dict(set=s, seed=r["seed"], severity=round(sev[r["seed"]], 3), offset_a=round(4 * sev[r["seed"]], 2),
                           airborne=airborne(r)) for s, r in drift],
        esc_oscillation=[dict(seed=r["seed"], branch=r["branch"], source_first=(r.get("source") or {}).get("first"))
                         for r in osc])


def main():
    chosen = pick()
    jobs = [(s, r["seed"], r, t) for s, r, t in chosen]
    with ProcessPoolExecutor(2, initializer=_init) as ex:
        flights = list(ex.map(replay, jobs))
        ctx = context(ex)
    for f in flights:                       # the short-flight shortcut must agree with the full replays
        h = next((c for c in ctx["healthy"] if c["seed"] == f["seed"]), None)
        if h and abs(h["ambient_c"] - f["ambient_c"]) > 0.06:
            raise RuntimeError(f"seed {f['seed']}: ambient shortcut disagrees with the full flight")
    out = dict(synthetic=True, release="v1.3.2", groups=GROUPS, rules=list(D.RULES),
               targets={k: sorted(v) for k, v in TARGET.items()},
               note="INT8 C reference on held-out simulated flights; scores are each detector's score divided by its "
                    "own alarm threshold (1 = that detector alone would alarm), 2 Hz maxima of 10 Hz windows.",
               flights=flights, context=ctx)
    text = json.dumps(out, separators=(",", ":"))
    (OUT / "analysis" / "error_analysis.json").write_text(text + "\n")
    page = (Path(__file__).with_name("error_analysis_page.html")).read_text(encoding="utf-8")
    (OUT / "analysis" / "error_analysis.html").write_text(page.replace("/*DATA*/null", text), encoding="utf-8")
    print(len(flights), "flights;", sum("reference" not in f["tags"] for f in flights), "with problems")


if __name__ == "__main__":
    main()
