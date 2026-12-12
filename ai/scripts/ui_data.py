"""Build the replay from the same INT8 C code as the board reference.

Run python -m scripts.ui_data from ai/. Preserve every change in the alarm or
its source, plus one sample per second for the background measurements.
"""
import json
import tempfile
import numpy as np
from pmdu import detectors as D
from pmdu.detectors import F
from pmdu.energy import EnergyEstimator
from pmdu.sim import simulate_flight, FlightConfig
from scripts import c_replay
from scripts.flight_replay import OUT, flights, replay, read_json

PICK = ["nominal", "esc_oscillation", "cell_resistance_rise", "payload_overcurrent", "rail_degradation", "connector_intermittent"]
TITLES = {"nominal": "Nominal flight", "esc_oscillation": "ESC oscillation", "cell_resistance_rise": "Cell resistance rise",
          "payload_overcurrent": "Camera overcurrent", "rail_degradation": "FC rail degradation",
          "connector_intermittent": "Intermittent connector"}


def sample_indices(alarm, source, latched=None):
    keep = np.arange(len(alarm)) % 10 == 0
    keep[1:] |= (alarm[1:] != alarm[:-1]) | (alarm[1:] & (source[1:] != source[:-1]))
    if latched is not None:
        keep[1:] |= latched[1:] != latched[:-1]
    keep[-1] = True
    return np.flatnonzero(keep)


def generate(exe):
    results = read_json("results.json")
    int8 = read_json("mcu_check.json")
    groups = [g for g in D.GROUPS if g != "context"]
    out = {"groups": groups, "rules": list(D.RULES), "flights": []}
    for want in PICK + ["source_changes"]:
        if want == "source_changes":
            data = simulate_flight(FlightConfig(seed=31064, fault="esc_oscillation", duration_s=360))
        else:
            candidates = [f for f in flights() if (f["fault"] or "nominal") == want]
            data = replay(candidates[1])
        meta = data["meta"]
        table = c_replay.run(exe, data)
        Xf = table[:, :32]
        r_s = table[:, 32] / results["physics_rules"]["tau"]
        ae_s = table[:, 33] / int8["tau_ae_int8"]
        hyb = table[:, 34] / int8["tau_hybrid_int8"]
        armed, alarm = table[:, 35].astype(bool), table[:, 36].astype(bool)
        top_final, top_rule = table[:, 37:39].astype(int).T
        gm = np.stack([D.smooth(v) for v in table[:, 40:49].T])
        latched = table[:, 49].astype(bool)
        # energy estimate
        cells = 6
        est = EnergyEstimator(cells, meta["cap_ah"])
        soc, trem = [], []
        for k in range(len(Xf)):
            vm = Xf[k, F["v_cell_mean"]] * cells
            s_, t_ = est.step(vm, Xf[k, F["i_pack_mean"]], Xf[k, F["r_pack_mohm"]] / 1000, armed[k])
            soc.append(s_); trem.append(t_)
        rec = []
        for k in sample_indices(alarm, top_final, latched):
            x = Xf[k]
            rec.append([int(k) / 10, round(float(x[F["v_cell_mean"]]) * cells, 2), round(float(x[F["v_cell_min"]]), 3),
                        round(float(x[F["i_pack_mean"]]), 1), round(float(x[F["ia_mean"]]), 2), round(float(x[F["ib_mean"]]), 2),
                        round(float(x[F["i_fc_mean"]]), 2), round(float(x[F["v_fc_mean"]]), 3),
                        round(float(x[F["i_tel_mean"]]), 2), round(float(x[F["i_cam_mean"]]), 2),
                        round(float(x[F["t_board"]]), 1), round(float(x[F["r_pack_mohm"]]), 1),
                        round(float(soc[k]) * 100, 1), None if not np.isfinite(trem[k]) else round(float(trem[k])),
                        round(float(r_s[k]), 3), round(float(ae_s[k]), 3), round(float(hyb[k]), 3), int(alarm[k]),
                        int(top_final[k]), int(top_rule[k]), int(armed[k]), int(latched[k]),
                        [int(round(100 * v / max(gm[:, k].max(), 1e-9))) for v in gm[:, k]]])
        out["flights"].append(dict(key=want, title=TITLES.get(want, "ESC source changes"), seed=meta["seed"], onset=meta["onset_s"], cam_sp=meta["cam_sp"],
                                   cap_ah=round(meta["cap_ah"], 1), mass=round(meta["mass_kg"], 1), rec=rec))
        print(want, len(rec), "alarm windows", int(alarm.sum()))
    out["cols"] = ["t", "v_pack", "v_cell_min", "i_pack", "i_esc_a", "i_esc_b", "i_fc", "v_fc", "i_tel", "i_cam",
                   "t_board", "r_pack_mohm", "soc", "t_rem_s", "rules", "ae", "hybrid", "alarm", "top_group", "top_rule", "armed", "latched",
                   "group_err_pct"]
    return out


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        out = generate(c_replay.build(folder))
    path = OUT.parents[1] / "ui" / "demo_data.js"
    path.write_text("window.PMDU_DEMO=" + json.dumps(out, separators=(",", ":"), allow_nan=False)
                    + ";\n", encoding="utf-8")
