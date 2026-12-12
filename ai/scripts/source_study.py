"""Compare two ways to name the source of an alarm on the same synthetic flights."""
import argparse
import json
from collections import defaultdict

import numpy as np

from pmdu import detectors as D
from scripts.flight_replay import FrozenModel, GROUPS, OUT, flights, replay, targets
from scripts.train_eval import WIN_S
from pmdu.sim import FAULT_TYPES, FlightConfig, simulate_flight


def recent_source(p):
    """Credit each window's winning rule to its source, then sum credit over the alarm filter."""
    values = np.vstack([p.rules[name] for name in D.RULE_GROUP])
    winner = values.argmax(0)
    strength = values.max(0)
    branch = np.where(D.esc_branch(p.rules) == 0, GROUPS.index("ESC A"), GROUPS.index("ESC B"))
    lookup = np.array([GROUPS.index(g) if g != "ESC" else -1 for g in D.RULE_GROUP.values()])
    source = lookup[winner]
    source = np.where(source < 0, branch, source)
    # D.smooth uses the current sample alone until a full five-window history exists.
    credit = np.vstack([D.smooth(np.where(source == i, strength, 0.0)) for i in range(len(GROUPS))])
    use_rules = p.scores["physics_rules"] >= p.ae_normalized
    return np.where(use_rules, credit.argmax(0), D.explain(p.ae_top, p.rules, GROUPS))


def observe(score, tau, onset, labels, expected):
    """Stop follow-up when the first new event ends. A later alarm cannot fill a missing reading."""
    start = D.first_new_alarm(score, tau, start=onset)
    if start is None:
        return None
    active = D.run_min(score) > tau
    active[:onset] = False
    stop = np.flatnonzero(~active[start:])
    event = labels[start:start + stop[0]] if stop.size else labels[start:]
    correct = np.isin(event, expected)
    hits = np.flatnonzero(correct)
    return dict(length=len(event), first_hit=int(hits[0]) if hits.size else None,
                changes=int(np.count_nonzero(np.diff(event))),
                checks=[bool(correct[i]) if i < len(event) else None for i in (0, 5, 10)],
                active=int(active.sum()), correct=int(np.isin(labels[active], expected).sum()))


def summarize(records):
    events = [r for r in records if r is not None]
    out = dict(flights=len(records), detected=len(events))
    for j, name in enumerate(("first", "after_0_5s", "after_1s")):
        checks = [r["checks"][j] for r in events]
        out[name] = dict(correct=checks.count(True), available=len(events) - checks.count(None))
    times = [r["first_hit"] * WIN_S for r in events if r["first_hit"] is not None]
    out.update(first_event_ever_correct=len(times),
               median_time_to_correct_s=float(np.median(times)) if times else None,
               first_events_with_changes=sum(r["changes"] > 0 for r in events),
               changes=sum(r["changes"] for r in events),
               transitions=sum(r["length"] - 1 for r in events),
               correct_active_windows=sum(r["correct"] for r in events),
               active_windows=sum(r["active"] for r in events))
    return out


def study(rows, tau):
    results = {k: defaultdict(list) for k in ("current", "recent")}
    paired = {"improved": [], "worsened": []}
    for f, p in rows:
        onset = int(f["onset_s"] / WIN_S)
        first = []
        for method, labels in (("current", p.driver()), ("recent", recent_source(p))):
            record = observe(p.scores["hybrid_rules_ae"], tau, onset, labels, targets(f))
            results[method][f["fault"]].append(record)
            results[method]["all"].append(record)
            first.append(record is not None and record["checks"][0])
        if first[0] != first[1]:
            paired["improved" if first[1] else "worsened"].append(f["seed"])
    report = {k: {c: summarize(v) for c, v in data.items()} for k, data in results.items()}
    return dict(synthetic=True, hybrid_threshold=tau, first_alarm_seed_changes=paired, **report)


def fresh_configs():
    for i in range(14 * len(FAULT_TYPES)):
        yield FlightConfig(seed=31000 + i, fault=FAULT_TYPES[i % len(FAULT_TYPES)], duration_s=360.0)


def fresh_rows(model):
    for cfg in fresh_configs():
        data = simulate_flight(cfg)
        yield data["meta"], model.predict(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="run 98 new six-minute flights")
    args = parser.parse_args()
    model = FrozenModel()
    if args.fresh:
        rows = fresh_rows(model)
    else:
        rows = ((f, model.predict(replay(f))) for f in flights() if f["fault"])
    report = study(rows, model.tau["hybrid_rules_ae"])
    report["sample"] = "seeds 31000-31097" if args.fresh else "original S1000 test flights"
    name = "source_study_fresh.json" if args.fresh else "source_study.json"
    dest = OUT / "analysis" / name
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for method in ("current", "recent"):
        print(method, report[method]["all"])


if __name__ == "__main__":
    main()
