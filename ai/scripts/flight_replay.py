"""Replay the frozen S1000 model one simulated flight at a time. No training or threshold tuning."""
from dataclasses import dataclass
import io
import json
from pathlib import Path
import pickle
import zipfile

import numpy as np

from pmdu import detectors as D
from pmdu.features import FEATURE_NAMES, extract
from pmdu.sim import FlightConfig, simulate_flight
from scripts.explain_eval import TARGET

OUT = Path(__file__).resolve().parents[1] / "out"
GROUPS = [name for name in D.GROUPS if name != "context"]
METHODS = ("fixed_thresholds", "physics_rules", "autoencoder", "hybrid_rules_ae")


def read_json(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def flights():
    return [f for f in read_json("flights.json")["flights"]
            if f["split"] == "test" and f["preset"] == "s1000_6s"]


def replay(f):
    data = simulate_flight(FlightConfig(**{k: f[k] for k in ("seed", "duration_s", "fault", "preset")}))
    for k in ("seed", "branch", "fault", "onset_s", "ramp_s"):
        if data["meta"][k] != f[k]:
            raise ValueError(f"Flight {f['seed']} no longer matches the recorded {k}")
    return data


def targets(f):
    names = {"ESC " + f["branch"]} if f["branch"] else TARGET[f["fault"]]
    return [GROUPS.index(g) for g in names]


def load_layers():
    """Read only the four Dense layers of the checked-in float model."""
    import pyfive
    with zipfile.ZipFile(OUT / "models/pmdu_ae.keras") as model:
        layers = json.loads(model.read("config.json"))["config"]["layers"]
        kinds = [(layer["class_name"], layer["config"].get("activation")) for layer in layers]
        if kinds != [("InputLayer", None)] + [("Dense", "relu")] * 3 + [("Dense", "linear")]:
            raise ValueError("Unexpected autoencoder architecture")
        with pyfive.File(io.BytesIO(model.read("model.weights.h5"))) as h:
            return [(h[f"layers/{name}/vars/0"][:], h[f"layers/{name}/vars/1"][:])
                    for name in ("dense", "dense_1", "dense_2", "dense_3")]


@dataclass
class Prediction:
    scores: dict
    rules: dict
    ae_top: np.ndarray
    ae_normalized: np.ndarray

    def driver(self):
        return D.explain_driver(self.ae_top, self.rules, GROUPS,
                                self.scores["physics_rules"], self.ae_normalized)


class FrozenModel:
    def __init__(self):
        params = read_json("models/deploy_params.json")
        if (params["features"] != FEATURE_NAMES or params["window_ms"] != 100
                or params["smooth_windows"] != 5 or params["persist_windows"] != 3):
            raise ValueError("Unexpected feature order or alarm settings")
        self.cal = read_json("calibration.json")["s1000_6s"]
        self.mu = np.array(params["mu"])
        self.sd = np.array(params["sd"])
        self.clip = params["z_clip"]
        results = read_json("results.json")
        self.tau = {k: results[k]["tau"] for k in METHODS}
        if self.tau["autoencoder"] != params["tau"] or self.tau["hybrid_rules_ae"] != params["tau_hybrid"]:
            raise ValueError("Results and model thresholds disagree")
        with (OUT / "models/physics_rules.pkl").open("rb") as src:
            rules = pickle.load(src)
        self.physics = D.PhysicsRules()
        self.physics.stats, self.physics.tau = rules["rules"], rules["tau"]
        self.layers = load_layers()

    def predict(self, data):
        X, _, _ = extract(data, self.cal)
        z = np.clip((X - self.mu) / self.sd, -self.clip, self.clip).astype(np.float32)
        rec = z
        for i, (weight, bias) in enumerate(self.layers):
            rec = rec @ weight + bias
            if i < len(self.layers) - 1:
                rec = np.maximum(rec, 0)
        errors = D.group_errors(z, rec)
        top = np.argmax(np.vstack([errors[g] for g in GROUPS]), axis=0)
        rules = self.physics.normalized(X)
        r = D.smooth(np.max(np.vstack(list(rules.values())), axis=0)).astype(np.float32)
        ae = D.smooth(((z - rec) ** 2).mean(1)).astype(np.float32)
        norm = ae / self.tau["autoencoder"]
        scores = dict(fixed_thresholds=D.fixed_thresholds(X), physics_rules=r,
                      autoencoder=ae, hybrid_rules_ae=np.maximum(r, norm))
        return Prediction(scores, rules, top, norm)
