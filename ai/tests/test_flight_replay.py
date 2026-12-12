"""Small checks for the optional offline replay tools."""
import numpy as np
import pytest

from scripts.flight_replay import FrozenModel, GROUPS, flights, targets


def test_s1000_test_split():
    rows = flights()
    assert len({f["seed"] for f in rows}) == len(rows) == 128
    assert sum(f["fault"] is None for f in rows) == 30
    assert targets({"fault": "esc_friction", "branch": "B"}) == [GROUPS.index("ESC B")]


def test_frozen_prediction(monkeypatch):
    pytest.importorskip("pyfive")
    model = FrozenModel()
    # Zero standardized inputs give the same reconstruction in each window.
    X = np.tile(model.mu, (12, 1))
    monkeypatch.setattr("scripts.flight_replay.extract", lambda data, cal: (X, None, None))
    p = model.predict({})
    assert p.driver().shape == (len(X),)
    assert np.all(np.isfinite(p.scores["autoencoder"]))
    assert p.scores["autoencoder"][0] > 0
    np.testing.assert_allclose(p.scores["autoencoder"], p.scores["autoencoder"][0])
    np.testing.assert_array_equal(p.scores["hybrid_rules_ae"],
                                  np.maximum(p.scores["physics_rules"], p.ae_normalized))
