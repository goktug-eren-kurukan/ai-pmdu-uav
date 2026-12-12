import json
import math
from pathlib import Path

import numpy as np

from pmdu.energy import EnergyEstimator
from scripts import holdout_eval as H

OUT = Path(__file__).resolve().parents[1] / "out"


def test_holdout_seeds_were_never_used_elsewhere():
    used = {f["seed"] for f in json.loads((OUT / "flights.json").read_text())["flights"]}
    used |= set(range(1, 17)) | set(range(31000, 31098)) | set(range(42000, 42035)) | {90001, 90002}
    sets = [set(f) | set(n) for f, n in H.SETS.values()]
    for held, (faulty, nominal) in zip(sets, H.SETS.values()):
        assert not held & used
        assert len(faulty) == 98 and len(nominal) * H.NOMINAL_DURATION_S / 3600 >= 30
    assert not sets[0] & sets[1]


def test_retriggers_within_ten_seconds_count_once():
    assert H.merged([]) == 0
    assert H.merged([10, 50, 120, 400, 401]) == 2      # 10 -> 50 -> 120 chain, then 400 -> 401
    assert H.onsets([0, 1, 1, 0, 1, 0, 0, 1]).tolist() == [1, 4, 7]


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
