"""Test a short confirmation period for source changes. The alarm itself is untouched."""
import json
from collections import deque

import numpy as np

from pmdu import detectors as D
from pmdu.sim import FAULT_TYPES, FlightConfig, simulate_flight
from scripts.flight_replay import GROUPS, FrozenModel, OUT, flights, replay, targets
from scripts.source_study import fresh_rows, recent_source
from scripts.train_eval import WIN_S

UNKNOWN = -1
CONFIRM = 5
REFERENCE = int(30 / WIN_S)


def stable_source(labels, active):
    """Show the first estimate immediately. Confirm a replacement over 0.5 s."""
    if len(labels) != len(active):
        raise ValueError("Expected one label per alarm sample")
    shown = np.full(len(labels), UNKNOWN, dtype=int)
    history = deque(maxlen=CONFIRM)
    current = UNKNOWN
    for i, (value, on) in enumerate(zip(labels, active)):
        if not on:
            history.clear()
            continue
        if not history:
            current = value
        history.append(value)
        if len(history) == CONFIRM:
            if history.count(value) == CONFIRM:
                current = value
            elif history.count(current) < 2:
                current = UNKNOWN
        shown[i] = current
    return shown


def describe(event, expected):
    ok = np.isin(event, expected)
    hits = np.flatnonzero(ok)
    unknown = int(np.count_nonzero(event == UNKNOWN))
    return dict(first_correct=bool(ok[0]), changes=int(np.count_nonzero(np.diff(event))),
                first_correct_s=round(float(hits[0]) * WIN_S, 1) if len(hits) else None,
                windows=len(event), wrong=len(event) - int(ok.sum()) - unknown, unknown=unknown)


def branch_evidence(p, labels, active):
    """For an AI-led ESC alarm, compare both symptoms to each motor's own recent history."""
    esc = [GROUPS.index(k) for k in ("ESC A", "ESC B")]
    x = np.stack([p.rules[f"ESC {b} {symptom}"] for b in "AB"
                  for symptom in ("residual", "oscillation")])
    smoothed = np.stack([D.smooth(row) for row in x])
    result = labels.copy()
    edges = np.diff(np.r_[False, active, False].astype(int))
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if start < REFERENCE:
            continue
        ref = smoothed[:, start - REFERENCE:start]
        center = np.median(ref, axis=1, keepdims=True)
        spread = np.median(np.abs(ref - center), axis=1, keepdims=True)
        if np.any(spread < 1e-6):
            continue
        z = (smoothed[:, start:end] - center) / spread
        which = np.argmax(z, axis=0) // 2
        # Keep the existing branch for a strong rule or when the AI points outside the ESC family.
        weak = x[:, start:end].max(0) < 1.0
        ai_leads = p.ae_normalized[start:end] > p.scores["physics_rules"][start:end]
        sel = np.isin(labels[start:end], esc) & weak & ai_leads
        result[start:end] = np.where(sel, np.take(esc, which), labels[start:end])
    return result


def compare(rows, tau):
    details = []
    misses = []
    for f, p in rows:
        score = p.scores["hybrid_rules_ae"]
        start = D.first_new_alarm(score, tau, start=int(f["onset_s"] / WIN_S))
        if start is None:
            misses.append(f["seed"])
            continue
        active = D.run_min(score) > tau
        labels = recent_source(p)
        filtered = stable_source(branch_evidence(p, labels, active), active)
        ends = np.flatnonzero(~active[start:])
        event = slice(start, start + ends[0] if len(ends) else None)
        details.append(dict(seed=f["seed"], fault=f["fault"],
                            recent=describe(labels[event], targets(f)),
                            confirmed=describe(filtered[event], targets(f))))
    result = dict(flights=len(details) + len(misses), misses=misses)
    for key in ("recent", "confirmed"):
        alarms = [r[key] for r in details]
        result[key] = {k: sum(a[k] for a in alarms) for k in
                       ("first_correct", "windows", "changes", "wrong", "unknown")}
        result[key]["never_correct"] = sum(a["first_correct_s"] is None for a in alarms)
    result["changed_or_incorrect"] = [r for r in details if r["recent"] != r["confirmed"]
                                      or not r["recent"]["first_correct"]]
    return result


def holdout_rows(model):
    for i in range(5 * len(FAULT_TYPES)):
        cfg = FlightConfig(seed=42000 + i, fault=FAULT_TYPES[i % len(FAULT_TYPES)], duration_s=360.0)
        data = simulate_flight(cfg)
        yield data["meta"], model.predict(data)


def study(model):
    tau = model.tau["hybrid_rules_ae"]
    original = ((f, model.predict(replay(f))) for f in flights() if f["fault"])
    return dict(synthetic=True, confirm_windows=CONFIRM, original=compare(original, tau),
                fresh=compare(fresh_rows(model), tau), holdout=compare(holdout_rows(model), tau))


if __name__ == "__main__":
    report = study(FrozenModel())
    path = OUT / "analysis" / "stable_source.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
