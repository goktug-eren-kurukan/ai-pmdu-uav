"""Compare frozen detectors under added pack current noise or delayed commands."""
import json
import numpy as np

from pmdu import detectors as D
from scripts.flight_replay import FrozenModel, OUT, METHODS, flights, replay, targets
from scripts.train_eval import WIN_S, evaluate
from pmdu.sim import CMD_RATE

COMMANDS = ("cmd_a", "cmd_b", "cmd_mean", "cmd_p15")
CASES = ("baseline", "noise_2x", "noise_3x", "noise_5x", "delay_20ms", "delay_60ms", "delay_100ms")


def perturb(data, case):
    """Change one input at a time, leaving the flight and all other inputs unchanged."""
    if case not in CASES:
        raise ValueError(case)
    out = data.copy()
    if case.startswith("noise_"):
        factor = int(case[6:-1])
        # Same independent noise trace at every level. The simulated ADC already adds 0.06 A RMS.
        rng = np.random.default_rng([data["meta"]["seed"], 20261212])
        current = data["i_pack"]
        extra = rng.normal(0, 0.06 * np.sqrt(factor**2 - 1), current.shape)
        out["i_pack"] = (current + extra).astype(current.dtype)
    if case.startswith("delay_"):
        delay_ms = int(case[6:-2])
        if delay_ms * CMD_RATE % 1000:
            raise ValueError("Delay must be a whole command interval")
        n = delay_ms * CMD_RATE // 1000
        for name in COMMANDS:
            x = data[name]
            out[name] = np.pad(x, (n, 0), mode="edge")[:len(x)]
    return out


def study(rows, tau):
    """Use the same flights and fixed thresholds for every detector and condition."""
    samples = {case: {m: [] for m in METHODS} for case in CASES}
    first = {case: {} for case in CASES}
    meta, ids = [], []
    for i, (f, cases) in enumerate(rows):
        meta.append(f)
        ids.append(np.full(f["n_win"], i))
        for case in CASES:
            scores, labels = cases[case]
            for method in METHODS:
                samples[case][method].append(scores[method])
            if f["fault"]:
                a = D.first_new_alarm(scores["hybrid_rules_ae"], tau["hybrid_rules_ae"],
                                      start=int(f["onset_s"] / WIN_S))
                if a is not None:
                    first[case][f["seed"]] = bool(labels[a] in targets(f))

    fid = np.concatenate(ids)
    report = {}
    for case, methods in samples.items():
        report[case] = {}
        for method, parts in methods.items():
            r = evaluate(method, np.concatenate(parts), fid, meta, range(len(meta)), tau[method])
            recs = [v for group in r["_recs"].values() for v in group]
            delays = [v["delay_s"] for v in recs if v["detected"]]
            summary = {key: r[key] for key in (
                "detected", "n_faulty", "nominal_false_alarm_events", "nominal_hours",
                "false_alarms_per_10h", "preonset_false_alarm_events", "preonset_hours", "per_class")}
            summary["median_delay_s"] = float(np.median(delays)) if delays else None
            if method == "hybrid_rules_ae":
                summary["first_source_correct"] = sum(first[case].values())
                summary["first_source_available"] = len(first[case])
            report[case][method] = summary
    return dict(synthetic=True, thresholds=tau, seeds=[f["seed"] for f in meta], cases=report)


def predict_cases(model, data):
    cases = {}
    for case in CASES:
        p = model.predict(perturb(data, case))
        cases[case] = (p.scores, p.driver())
    return cases


def main():
    model = FrozenModel()
    rows = ((f, predict_cases(model, replay(f))) for f in flights())
    report = study(rows, model.tau)
    dest = OUT / "analysis" / "alarm_stress.json"
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, methods in report["cases"].items():
        print(name, [(k, v["detected"], v["nominal_false_alarm_events"]) for k, v in methods.items()])


if __name__ == "__main__":
    main()
