import json
import math
from pathlib import Path

import numpy as np

from pmdu.energy import EnergyEstimator
from scripts import holdout_eval as H

OUT = Path(__file__).resolve().parents[1] / "out"


def test_holdout_seeds_were_never_used_elsewhere():
    used = {f["seed"] for f in json.loads((OUT / "flights.json").read_text())["flights"]}
    used |= set(range(1, 17)) | set(range(31000, 31098)) | set(range(42000, 42035)) | {90001, 90002, 777, 4242}
    used |= set(range(5000, 5020)) | {s + 100 * j for s in range(5000, 5020) for j in (1, 2, 3)}   # energy_eval
    sets = [set(f) | set(n) for f, n in H.SETS.values()]
    for held, (faulty, nominal) in zip(sets, H.SETS.values()):
        assert not held & used
        assert len(faulty) == 98 and len(nominal) * H.NOMINAL_DURATION_S / 3600 >= 30
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert not sets[i] & sets[j]


def test_alarm_episode_holds_ten_seconds_after_the_alarm_ends():
    from pmdu import detectors as D
    a = np.zeros(400, bool)
    a[10:30] = True            # 2 s alarm, ends at window 30
    a[125:127] = True          # re-trigger 95 windows after the end: same episode
    a[227:230] = True          # 100 quiet windows after 127: still held, same episode
    a[331:333] = True          # 101 quiet windows after 230: new episode
    assert D.latch(a)[30:130].all() and D.latch(a)[227 + 3 + 100 - 1] and not D.latch(a)[330]
    assert D.episodes(a).tolist() == [10, 331]
    assert H.onsets(a).tolist() == [10, 125, 227, 331]
    assert D.episodes(np.zeros(5, bool)).size == 0


def test_rate_interval_matches_the_zero_event_rule():
    r = H.rate_interval(0, 30.0)
    assert r["per_10h"] == 0
    assert math.isclose(r["upper95_one_sided"], -10 * math.log(0.05) / 30, rel_tol=1e-3)


def test_remaining_time_waits_for_take_off():
    est = EnergyEstimator(n_cells=6, cap_conf_ah=16.0)
    out = [est.step(23.0, 3.0 if k < 50 else 45.0, 0.02, armed=True)[1] for k in range(400)]
    assert all(np.isnan(out[:199])) and np.isfinite(out[199])
    # without the bias correction the 3 A spool-up current dominated for minutes
    assert out[-1] < 2000
