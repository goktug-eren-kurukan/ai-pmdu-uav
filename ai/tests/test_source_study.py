import numpy as np

from pmdu import detectors as D
from scripts.flight_replay import GROUPS, Prediction
from scripts.source_study import fresh_configs, observe, recent_source, summarize


def sample():
    rules = {k: np.zeros(7) for k in D.RULE_GROUP}
    rules["voltage dips"][1] = 20
    rules["ESC B residual"][:] = 2
    raw = np.max(np.vstack(list(rules.values())), axis=0)
    return Prediction({"physics_rules": D.smooth(raw)}, rules,
                      np.full(7, GROUPS.index("FC rail")), np.zeros(7))


def test_recent_source_uses_past_winners_then_forgets():
    p = sample()
    esc, battery = GROUPS.index("ESC B"), GROUPS.index("battery")
    assert p.driver()[4] == esc
    assert recent_source(p).tolist() == [esc, battery, esc, esc, battery, battery, esc]
    p.rules["voltage dips"][-1] = 999
    assert recent_source(p)[4] == battery
    other = sample()
    other.rules["voltage dips"][:] = 0
    assert np.all(recent_source(other) == esc)


def test_ae_driven_label_is_unchanged():
    p = sample()
    p.ae_normalized[:] = 100
    np.testing.assert_array_equal(recent_source(p), p.driver())


def test_later_event_does_not_fill_in_follow_up():
    score = np.r_[np.ones(5), 0, np.ones(4), 0, np.ones(18)]
    labels = np.zeros(len(score), dtype=int)
    labels[9:] = 1
    r = observe(score, 0.5, 3, labels, [1])
    assert r["checks"] == [False, None, None]
    assert r["changes"] == 1 and r["first_hit"] == 1
    assert observe(score[:5], 0.5, 3, labels[:5], [1]) is None
    summary = summarize([r, None])
    assert summary["flights"] == 2 and summary["detected"] == 1
    assert summary["after_0_5s"]["available"] == 0
    assert summary["median_time_to_correct_s"] == 0.1


def test_continuous_event_follow_up_and_no_correct_answer():
    labels = np.zeros(13, dtype=int)
    labels[7:] = 1
    r = observe(np.ones(13), 0.5, 0, labels, [1])
    assert r["checks"] == [False, True, True]
    assert r["first_hit"] == 5
    wrong = observe(np.ones(13), 0.5, 0, labels, [2])
    assert summarize([wrong])["median_time_to_correct_s"] is None


def test_fresh_seeds_are_separate_and_balanced():
    from collections import Counter
    from scripts.flight_replay import read_json
    original = {f["seed"] for f in read_json("flights.json")["flights"]}
    configs = list(fresh_configs())
    seeds = {c.seed for c in configs}
    assert len(seeds) == len(configs) == 98
    assert seeds.isdisjoint(original)
    assert set(Counter(c.fault for c in configs).values()) == {14}
