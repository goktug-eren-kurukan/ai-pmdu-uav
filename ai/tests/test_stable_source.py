from types import SimpleNamespace

import numpy as np

from scripts.stable_source import UNKNOWN, GROUPS, branch_evidence, stable_source, describe


def test_no_wait_for_warning_and_no_state_across_events():
    shown = stable_source([2, 3, 2, 3, 2, 2, 3], [True] * 5 + [False, True])
    assert shown.tolist() == [2, 2, 2, 2, 2, UNKNOWN, 3]


def test_a_wrong_answer_can_change_and_uncertainty_counts():
    shown = stable_source([2] + [3] * 5, np.ones(6, bool))
    assert shown.tolist() == [2, 2, 2, 2, UNKNOWN, 3]
    result = describe(shown, [3])
    assert result["unknown"] == 1 and result["wrong"] == 4
    assert result["first_correct_s"] == 0.5
    assert result["changes"] == 2


def test_conflicting_replacements_do_not_give_a_false_consensus():
    labels = [0, 1, 2, 1, 2, 1, 2, 1] + [2] * 5
    shown = stable_source(labels, np.ones(len(labels), bool))
    assert np.all(shown[4:-1] == UNKNOWN)
    assert shown[-1] == 2


def test_esc_uses_past_history_only_and_preserves_other_sources():
    n = 330
    rng = np.random.default_rng(42)
    rules = {f"ESC {b} {name}": rng.uniform(0.1, 0.15, n)
             for b in "AB" for name in ("oscillation", "residual")}
    rules["ESC A residual"] += 0.5
    rules["ESC B oscillation"][300:] += 0.35
    p = SimpleNamespace(rules=rules, ae_normalized=np.full(n, 2.0),
                        scores={"physics_rules": np.ones(n)})
    labels = np.full(n, GROUPS.index("ESC A"))
    labels[316] = GROUPS.index("battery")
    p.ae_normalized[317] = 0
    active = np.arange(n) >= 300
    out = branch_evidence(p, labels, active)
    assert out[315] == GROUPS.index("ESC B")
    assert out[316] == labels[316] and out[317] == labels[317]
    rules["ESC A residual"][318:] = 12
    updated = branch_evidence(p, labels, active)
    np.testing.assert_array_equal(updated[:318], out[:318])
    assert updated[318] == labels[318]
    np.testing.assert_array_equal(branch_evidence(p, labels, np.ones(n, bool)), labels)
