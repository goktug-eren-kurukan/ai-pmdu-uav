"""Test time matching for the advisory alarm with simulated packet arrival times."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np

from pmdu import detectors as D
from pmdu.features import CMD_PER_WIN
from pmdu.sim import CMD_RATE
from scripts.alarm_stress import COMMANDS
from scripts.flight_replay import FrozenModel, OUT, flights, replay
from scripts.train_eval import WIN_S

STEP_MS = 1000 // CMD_RATE
FRAME_MS = CMD_PER_WIN * STEP_MS
DELAYS = (0, 20, 60, 100)
HYBRID = "hybrid_rules_ae"


def align(received, sent_ms, arrived_ms, n_windows):
    """Match by source timestamp. Release a frame only after its inputs and earlier frames arrive."""
    sent, arrived = np.asarray(sent_ms), np.asarray(arrived_ms)
    n = n_windows * CMD_PER_WIN
    if (sent.ndim != 1 or sent.shape != arrived.shape or len(sent) < n
            or not np.all(np.isfinite(arrived)) or np.any(arrived < sent)
            or np.any(np.diff(arrived) < 0)):
        raise ValueError("Invalid packet times")
    order = np.argsort(sent)
    if not np.array_equal(sent[order], (np.arange(len(sent)) + 1) * STEP_MS):
        raise ValueError("Missing or duplicate command timestamp")
    if any(len(received[k]) != len(sent) for k in COMMANDS):
        raise ValueError("Incomplete command stream")
    matched = {k: received[k][order[:n]] for k in COMMANDS}
    last_packet = arrived[order[:n]].reshape(n_windows, CMD_PER_WIN).max(1)
    ends = (np.arange(n_windows) + 1) * FRAME_MS
    ready_ms = np.maximum.accumulate(np.maximum(ends, last_packet))
    return matched, ready_ms


def transport(data, delay_ms, n_windows):
    """Simulate a complete packet stream, including packets in transit at recording end."""
    n = n_windows * CMD_PER_WIN
    sent = (np.arange(n) + 1) * STEP_MS
    arrived = sent + delay_ms
    commands = {k: data[k][:n] for k in COMMANDS}
    # Without timestamps the receiver uses the last command available at each tick.
    # Hold the initial idle command until the first packet, as in alarm_stress.
    idx = np.searchsorted(arrived, sent, side="right") - 1
    naive = {k: np.where(idx >= 0, v[idx.clip(min=0)], 0) for k, v in commands.items()}
    matched, ready = align(commands, sent, arrived, n_windows)
    return naive, matched, ready


def measure(f, score, threshold, ready_ms):
    if f["fault"] is None:
        return dict(false_alarms=D.count_alarm_events(score, threshold))
    onset = int(f["onset_s"] / WIN_S)
    start = D.first_new_alarm(score, threshold, start=onset)
    result = dict(early=D.count_alarm_events(score[:onset], threshold), start=start)
    if start is not None:
        result["delay_s"] = float(ready_ms[start] / 1000 - f["onset_s"])
    return result


def run_flight(f):
    data = replay(f)
    model = FrozenModel()
    n = f["n_win"]
    ends = (np.arange(n) + 1) * FRAME_MS
    results = {}
    for delay in DELAYS:
        naive, matched, ready = transport(data, delay, n)
        for mode, commands, times in (("arrival", naive, ends), ("matched", matched, ready)):
            scores = model.predict({**data, **commands}).scores[HYBRID]
            results[mode, delay] = measure(f, scores, model.tau[HYBRID], times)
    return results


def summarize(rows):
    baseline = [r["matched", 0] for r in rows if "start" in r["matched", 0]]
    result = {}
    for delay in DELAYS:
        result[delay] = {}
        for mode in ("arrival", "matched"):
            samples = [r[mode, delay] for r in rows]
            faults = [s for s in samples if "start" in s]
            delays = [s["delay_s"] for s in faults if s["start"] is not None]
            result[delay][mode] = dict(
                healthy_flights=len(samples) - len(faults),
                false_alarms=sum(s.get("false_alarms", 0) for s in samples),
                early_alarms=sum(s["early"] for s in faults),
                faulty_flights=len(faults), missed=len(faults) - len(delays),
                changed_onsets=sum(s["start"] != b["start"] for s, b in zip(faults, baseline)),
                median_warning_delay_s=round(float(np.median(delays)), 4) if delays else None)
    return dict(synthetic=True, timing="end of measurement window + wait for commands", results=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        report = summarize(list(pool.map(run_flight, flights())))
    text = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "analysis" / "command_timing.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
