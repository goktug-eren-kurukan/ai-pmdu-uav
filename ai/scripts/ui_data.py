"""Demo data for the monitoring-interface prototype: a few test flights, 1 sample per second.

python -m scripts.ui_data -> ui/demo_data.js  (window.PMDU_DEMO = {...})
Each record follows the telemetry schema in docs/data_spec.md (one line per second here; 10 per second on the board).
"""
import json, os, pickle, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from pmdu import detectors as D
from pmdu.detectors import F
from pmdu.energy import EnergyEstimator
from scripts.train_eval import load

OUT = os.path.join(ROOT, "out")
PICK = ["nominal", "esc_oscillation", "cell_resistance_rise", "payload_overcurrent", "rail_degradation", "connector_intermittent"]
TITLES = {"nominal": "Nominal flight", "esc_oscillation": "ESC oscillation", "cell_resistance_rise": "Cell resistance rise",
          "payload_overcurrent": "Camera overcurrent", "rail_degradation": "FC rail degradation",
          "connector_intermittent": "Intermittent connector"}


def main():
    import tensorflow as tf
    X, y, armed, fid, flights = load()
    dep = json.load(open(os.path.join(OUT, "models", "deploy_params.json")))
    R = json.load(open(os.path.join(OUT, "results.json")))
    rules = pickle.load(open(os.path.join(OUT, "models", "physics_rules.pkl"), "rb"))
    pr = D.PhysicsRules(); pr.stats = rules["rules"]; pr.tau = rules["tau"]
    ae = tf.keras.models.load_model(os.path.join(OUT, "models", "pmdu_ae.keras"))
    mu, sd = np.array(dep["mu"]), np.array(dep["sd"])
    tau_r, tau_ae, tau_h = R["physics_rules"]["tau"], R["autoencoder"]["tau"], R["hybrid_rules_ae"]["tau"]
    groups = [g for g in D.GROUPS if g != "context"]
    out = {"groups": groups, "rules": list(D.RULES), "flights": []}
    for want in PICK:
        cand = [i for i, f in enumerate(flights) if f["split"] == "test" and f["preset"] == "s1000_6s"
                and (f["fault"] or "nominal") == want]
        i = cand[1] if len(cand) > 1 else cand[0]
        meta = flights[i]
        m = fid == i
        Xf = X[m]
        Z = np.clip((Xf - mu) / sd, -D.Z_CLIP, D.Z_CLIP)
        Rr = ae.predict(Z, batch_size=4096, verbose=0)
        ae_s = D.smooth(((Z - Rr) ** 2).mean(1)) / tau_ae
        rs = pr.rule_scores(Xf)
        rmat = np.vstack([D.smooth(rs[k] / pr.tau[k]) for k in D.RULES])
        r_s = D.smooth(pr(Xf)) / tau_r
        hyb = np.maximum(D.smooth(pr(Xf)), D.smooth(((Z - Rr) ** 2).mean(1)) / tau_ae) / tau_h
        alarm = D.run_min(hyb, 3) > 1.0
        ge = D.group_errors(Z, Rr)
        gm = np.vstack([D.smooth(ge[g]) for g in groups])
        r_term = D.smooth(pr(Xf)); a_term = D.smooth(((Z - Rr) ** 2).mean(1)) / tau_ae
        top_ae = np.argmax(np.vstack([ge[g] for g in groups]), 0)             # per window, as on the MCU
        rn = pr.normalized(Xf)
        top_final = D.explain_driver(top_ae, rn, groups, r_term, a_term)
        # same per-window rule ranking as explain_driver / the MCU, so the shown rule matches the named sub-system
        top_rule = np.where(r_term >= a_term, np.argmax(np.vstack([rn[k] for k in D.RULE_GROUP]), 0), -1)
        # energy estimate
        cells = 6
        est = EnergyEstimator(cells, meta["cap_ah"])
        soc, trem = [], []
        for k in range(len(Xf)):
            vm = Xf[k, F["v_cell_mean"]] * cells
            s_, t_ = est.step(vm, Xf[k, F["i_pack_mean"]], Xf[k, F["r_pack_mohm"]] / 1000, armed[m][k])
            soc.append(s_); trem.append(t_)
        rec = []
        for k in range(0, len(Xf), 10):
            x = Xf[k]
            rec.append([round(k / 10), round(float(x[F["v_cell_mean"]]) * cells, 2), round(float(x[F["v_cell_min"]]), 3),
                        round(float(x[F["i_pack_mean"]]), 1), round(float(x[F["ia_mean"]]), 2), round(float(x[F["ib_mean"]]), 2),
                        round(float(x[F["i_fc_mean"]]), 2), round(float(x[F["v_fc_mean"]]), 3),
                        round(float(x[F["i_tel_mean"]]), 2), round(float(x[F["i_cam_mean"]]), 2),
                        round(float(x[F["t_board"]]), 1), round(float(x[F["r_pack_mohm"]]), 1),
                        round(float(soc[k]) * 100, 1), None if not np.isfinite(trem[k]) else round(float(trem[k])),
                        round(float(r_s[k]), 3), round(float(ae_s[k]), 3), round(float(hyb[k]), 3), int(alarm[k]),
                        int(top_final[k]), int(top_rule[k]), int(armed[m][k]),
                        [int(round(100 * v / max(gm[:, k].max(), 1e-9))) for v in gm[:, k]]])
        out["flights"].append(dict(key=want, title=TITLES[want], onset=meta["onset_s"], cam_sp=meta["cam_sp"],
                                   cap_ah=round(meta["cap_ah"], 1), mass=round(meta["mass_kg"], 1), rec=rec))
        print(want, len(rec), "alarm windows", int(alarm.sum()))
    out["cols"] = ["t", "v_pack", "v_cell_min", "i_pack", "i_esc_a", "i_esc_b", "i_fc", "v_fc", "i_tel", "i_cam",
                   "t_board", "r_pack_mohm", "soc", "t_rem_s", "rules", "ae", "hybrid", "alarm", "top_group", "top_rule", "armed", "group_err_pct"]
    os.makedirs(os.path.join(ROOT, "ui"), exist_ok=True)
    s = "window.PMDU_DEMO=" + json.dumps(out, separators=(",", ":")) + ";\n"
    open(os.path.join(ROOT, "ui", "demo_data.js"), "w").write(s)
    print("bytes", len(s))


if __name__ == "__main__":
    main()
