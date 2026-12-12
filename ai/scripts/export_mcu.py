"""Export the trained diagnostic layer to C and verify the C code against Python.

python -m scripts.export_mcu
  -> firmware_ref/pmdu_model_data.h   (all constants: scaling, rules, int8 weights, thresholds)
  -> out/mcu_check.json               (C vs Python agreement on two fresh simulated flights)
"""
from __future__ import annotations
import json, math, os, pickle, subprocess, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from pmdu import detectors as D
from pmdu import features as FT
from pmdu.sim import simulate_flight, FlightConfig
from scripts.train_eval import load, tune_tau, CAL_ALLOW
from scripts.flight_replay import Prediction
from scripts.source_study import recent_source
from scripts.stable_source import branch_evidence, stable_source

OUT = os.path.join(ROOT, "out"); MOD = os.path.join(OUT, "models"); FW = os.path.join(ROOT, "firmware_ref")


def quantize_multiplier(real):
    if real == 0:
        return 0, 0
    q, shift = math.frexp(real)
    qf = int(round(q * (1 << 31)))
    if qf == (1 << 31):
        qf //= 2; shift += 1
    if shift < -31:
        return 0, 0
    return qf, shift


def interpreter(path, batch=None):
    import tensorflow as tf
    itp = tf.lite.Interpreter(model_path=path,
                              experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    if batch:
        itp.resize_tensor_input(itp.get_input_details()[0]["index"], [batch, FT.N_FEAT])
    itp.allocate_tensors()
    return itp


def ae_int8_scores(itp_path, Z):
    """Reference int8 AE scores (TFLite reference kernels), batched."""
    itp = interpreter(itp_path, batch=len(Z))
    ii, oo = itp.get_input_details()[0], itp.get_output_details()[0]
    (si, zi), (so, zo) = ii["quantization"], oo["quantization"]
    q = np.clip(np.round(Z / si) + zi, -128, 127).astype(np.int8)   # same rounding as C roundf (half away)
    itp.set_tensor(ii["index"], q); itp.invoke()
    r = (itp.get_tensor(oo["index"]).astype(np.float32) - zo) * so
    return ((Z - r) ** 2).mean(1), r


def ae_int8_top(itp_path, Z, groups):
    """Group with the largest INT8-AE reconstruction error per window (what the C code reports before the rules)."""
    _, r = ae_int8_scores(itp_path, Z)
    ge = D.group_errors(Z, r)
    return np.argmax(np.vstack([ge[g] for g in groups]), 0)


def c_array(name, ctype, arr, per_line=16):
    arr = np.asarray(arr).ravel()
    def fmt(v):
        t = f"{float(v):.9g}"
        if not any(ch in t for ch in ".en"):
            t += ".0"
        return t + "f"
    body = ",".join(("\n  " if i % per_line == 0 else "") + (fmt(v) if ctype == "float" else str(int(v)))
                    for i, v in enumerate(arr))
    return f"static const {ctype} {name}[{len(arr)}] = {{{body}\n}};\n"


def main():
    dep = json.load(open(os.path.join(MOD, "deploy_params.json")))
    rules = pickle.load(open(os.path.join(MOD, "physics_rules.pkl"), "rb"))
    tfl = os.path.join(MOD, "pmdu_ae_int8.tflite")
    mu, sd = np.array(dep["mu"], np.float32), np.array(dep["sd"], np.float32)
    cal = dep["calibration"]

    # ---- int8 layers
    itp = interpreter(tfl)
    td = {t["index"]: t for t in itp.get_tensor_details()}
    ops = [o for o in itp._get_ops_details() if o["op_name"] == "FULLY_CONNECTED"]
    assert len(ops) == 4, [o["op_name"] for o in itp._get_ops_details()]
    layers = []
    for o in ops:
        i_t, w_t, b_t = (td[k] for k in o["inputs"])
        o_t = td[o["outputs"][0]]
        si = i_t["quantization_parameters"]["scales"][0]; zi = int(i_t["quantization_parameters"]["zero_points"][0])
        so = o_t["quantization_parameters"]["scales"][0]; zo = int(o_t["quantization_parameters"]["zero_points"][0])
        ws = w_t["quantization_parameters"]["scales"]
        W = itp.get_tensor(w_t["index"]); B = itp.get_tensor(b_t["index"])
        if len(ws) == 1:
            ws = np.full(W.shape[0], ws[0])
        mult, shift = zip(*[quantize_multiplier(float(si) * float(w) / float(so)) for w in ws])
        layers.append(dict(W=W, B=B, M=mult, S=shift, zi=zi, zo=zo, si=si, so=so, relu=None))
    in_d, out_d = itp.get_input_details()[0], itp.get_output_details()[0]
    # activation lower bound: fused ReLU -> output zero point, last layer -> -128
    for k, L in enumerate(layers):
        L["lo"] = L["zo"] if k < 3 else -128
    print("layers", [L["W"].shape for L in layers], "input q", in_d["quantization"], "output q", out_d["quantization"])

    # ---- thresholds for the int8 path, tuned on validation exactly as in train_eval
    X, y, armed, fid, flights = load()
    split = np.array([f["split"] for f in flights])
    val_ids = np.flatnonzero(split == "val")
    vsel = np.isin(fid, val_ids)
    Zv = np.clip((X[vsel] - mu) / sd, -D.Z_CLIP, D.Z_CLIP).astype(np.float32)
    s_ae_v, _ = ae_int8_scores(tfl, Zv)
    pr = D.PhysicsRules(); pr.stats = rules["rules"]; pr.tau = rules["tau"]
    s_r_v = pr(X[vsel])
    fv = fid[vsel]
    sm = lambda s: np.concatenate([D.smooth(s[fv == f]) for f in val_ids])
    fv_sorted = np.concatenate([fv[fv == f] for f in val_ids])
    s_ae_vs, s_r_vs = sm(s_ae_v), sm(s_r_v)
    tau_ae = tune_tau([s_ae_vs[fv_sorted == f] for f in val_ids], allow=CAL_ALLOW)
    hyb = np.maximum(s_r_vs, s_ae_vs / tau_ae)
    tau_h = tune_tau([hyb[fv_sorted == f] for f in val_ids], allow=CAL_ALLOW)
    print("int8 tau_ae %.4f tau_hybrid %.4f" % (tau_ae, tau_h))
    # INT8 must track the float model on healthy calibration flights, or the AE term changes meaning on the MCU
    import tensorflow as tf
    ae_f = tf.keras.models.load_model(os.path.join(MOD, "pmdu_ae.keras"))
    sub = np.random.default_rng(0).choice(len(Zv), min(200000, len(Zv)), replace=False)
    s_f = ((Zv[sub] - ae_f.predict(Zv[sub], batch_size=8192, verbose=0)) ** 2).mean(1)
    agree = dict(median_ratio_int8_to_float=float(np.median(s_ae_v[sub]) / np.median(s_f)),
                 score_corr=float(np.corrcoef(s_ae_v[sub], s_f)[0, 1]),
                 tau_ratio_int8_to_float=float(tau_ae / dep["tau"]))
    print("int8 vs float", agree)
    assert 0.7 < agree["median_ratio_int8_to_float"] < 1.5 and agree["score_corr"] > 0.9, \
        f"INT8 model does not track the float model: {agree}"

    # ---- rules table
    kind, ri, rj, rabs, med, mad, tau = [], [], [], [], [], [], []
    F = D.F
    spec = {"R_int high": (0, "r_pack_mohm", None), "R_int drift": (0, "r_drift_mohm", None),
            "voltage dips": (0, "v_dip_cnt", None), "ESC A residual": (0, "ia_resid", None),
            "ESC B residual": (0, "ib_resid", None), "ESC A-B residual": (1, "ia_resid", "ib_resid"),
            "ESC A oscillation": (2, "ia_lfo", "ia_mean"), "ESC B oscillation": (2, "ib_lfo", "ib_mean"),
            "FC rail voltage": (0, "v_fc_mean", None), "FC rail ripple": (0, "v_fc_rip", None),
            "camera power": (0, "p_cam_mean", None), "camera rail error": (0, "v_cam_err", None),
            "pack current residual": (0, "ipack_resid", None)}
    rule_names = list(D.RULES)
    for k in rule_names:
        kd, a, b = spec[k]
        m_, s_, side = rules["rules"][k]
        kind.append(kd); ri.append(F[a]); rj.append(F[b] if b else 0); rabs.append(1 if side == "abs" else 0)
        med.append(m_); mad.append(s_); tau.append(rules["tau"][k])

    groups = [g for g in FT.GROUPS if g != "context"]
    fg = [-1] * FT.N_FEAT
    for gi, g in enumerate(groups):
        for n in FT.GROUPS[g]:
            fg[F[n]] = gi

    h = ["/* AUTO-GENERATED by scripts/export_mcu.py — do not edit. Trained on SIMULATED data. */",
         "#ifndef PMDU_MODEL_DATA_H", "#define PMDU_MODEL_DATA_H", "#include <stdint.h>", "",
         f"#define PMDU_DI_MIN {FT.DI_MIN}f", f"#define PMDU_R_ALPHA {FT.R_ALPHA}f", f"#define PMDU_DIP_FRAC {FT.DIP_FRAC}f",
         f"#define PMDU_LAG_MIX {FT.LAG_MIX}f", f"#define PMDU_R_REF_WIN {FT.R_REF_WIN}",
         f"#define PMDU_K_ESC {cal['k_esc']:.9g}f", f"#define PMDU_K_PACK {cal['k_pack']:.9g}f", f"#define PMDU_K_AV {cal['k_av']:.9g}f",
         f"#define PMDU_N_RULES {len(rule_names)}", f"#define PMDU_N_GROUPS {len(groups)}",
         f"#define PMDU_RULE_ESC_A_RES {rule_names.index('ESC A residual')}", f"#define PMDU_RULE_ESC_A_OSC {rule_names.index('ESC A oscillation')}",
         f"#define PMDU_RULE_ESC_B_RES {rule_names.index('ESC B residual')}", f"#define PMDU_RULE_ESC_B_OSC {rule_names.index('ESC B oscillation')}",
         f"#define PMDU_GROUP_ESC_A {groups.index('ESC A')}", f"#define PMDU_GROUP_ESC_B {groups.index('ESC B')}", f"#define PMDU_GROUP_ESC_BAL {groups.index('ESC balance')}",
         f"#define AE_H1 {layers[0]['W'].shape[0]}", f"#define AE_H2 {layers[1]['W'].shape[0]}",
         f"#define AE_IN_SCALE {in_d['quantization'][0]:.9g}f", f"#define AE_IN_ZP {in_d['quantization'][1]}",
         f"#define AE_OUT_SCALE {out_d['quantization'][0]:.9g}f", f"#define AE_OUT_ZP {out_d['quantization'][1]}",
         f"#define TAU_AE {tau_ae:.9g}f", f"#define PMDU_Z_CLIP {D.Z_CLIP}f", f"#define TAU_HYBRID {tau_h:.9g}f", ""]
    src = "\n".join(h) + "\n"
    src += c_array("FEAT_MU", "float", mu) + c_array("FEAT_SD", "float", sd)
    src += c_array("FEAT_GROUP", "int8_t", fg)
    src += c_array("RULE_KIND", "uint8_t", kind) + c_array("RULE_I", "uint8_t", ri) + c_array("RULE_J", "uint8_t", rj)
    src += c_array("RULE_ABS", "uint8_t", rabs) + c_array("RULE_MED", "float", med)
    src += c_array("RULE_MAD", "float", mad) + c_array("RULE_TAU", "float", tau)
    src += c_array("RULE_GROUP", "int8_t", [-1 if D.RULE_GROUP[k] == "ESC" else groups.index(D.RULE_GROUP[k])
                                            for k in rule_names])  # -1: ESC, branch from the rules
    for k, L in enumerate(layers):
        src += c_array(f"AE_W{k}", "int8_t", L["W"]) + c_array(f"AE_B{k}", "int32_t", L["B"])
        src += c_array(f"AE_M{k}", "int32_t", L["M"]) + c_array(f"AE_S{k}", "int8_t", L["S"])
        src += f"#define AE_ZP_IN{k} {L['zi']}\n#define AE_ZP_OUT{k} {L['zo']}\n#define AE_LO{k} {L['lo']}\n"
    src += "\nstatic const char *const PMDU_GROUP_NAMES_DATA[] = {" + ",".join(f'"{g}"' for g in groups) + "};\n"
    src += "\n#endif\n"
    open(os.path.join(FW, "pmdu_model_data.h"), "w").write(src)
    flash = sum(L["W"].size + 4 * L["B"].size + 5 * len(L["M"]) for L in layers) + 4 * (2 * FT.N_FEAT + 3 * len(rule_names))
    print("model constants ~%d bytes of flash" % flash)

    # ---- fresh test flights -> raw binary for C, Python reference outputs
    checks, refs = {}, {}
    for tag, cfg in (("nominal", FlightConfig(seed=90001, duration_s=150)),
                     ("esc_oscillation", FlightConfig(seed=90002, duration_s=150, fault="esc_oscillation",
                                                      fault_onset_s=50, fault_ramp_s=40, severity=1.0))):
        d = simulate_flight(cfg)
        Xp, _, arm_p = FT.extract(d, cal)
        nw = len(Xp)
        raw = np.zeros((nw, 10 * FT.WIN + 4 * FT.CMD_PER_WIN), np.float32)
        for j, k in enumerate(("v_pack", "i_pack", "i_esc_a", "i_esc_b", "i_fc", "v_fc", "i_tel", "i_cam", "v_cam", "t_board")):
            raw[:, j * FT.WIN:(j + 1) * FT.WIN] = np.asarray(d[k][:nw * FT.WIN]).reshape(nw, FT.WIN)
        o = 10 * FT.WIN
        for j, k in enumerate(("cmd_a", "cmd_b", "cmd_mean", "cmd_p15")):
            raw[:, o + j * 5:o + (j + 1) * 5] = np.asarray(d[k][:nw * 5]).reshape(nw, 5)
        rp = os.path.join(OUT, f"tv_{tag}.bin")
        hdr = np.array([nw, d["n_cells"]], np.int32).tobytes() + np.array([d["cam_sp"]], np.float32).tobytes()
        open(rp, "wb").write(hdr + raw.tobytes())
        Zp = np.clip((Xp - mu) / sd, -D.Z_CLIP, D.Z_CLIP).astype(np.float32)
        s_ae, _ = ae_int8_scores(tfl, Zp)
        s_r = pr(Xp)
        s_ae_s, s_r_s = D.smooth(s_ae), D.smooth(s_r)
        hy = np.maximum(s_r_s, s_ae_s / tau_ae)
        alarm_py = D.run_min(hy, 3) > tau_h
        # Python explanation (driver rule) with the INT8 AE's group, for window-by-window comparison with C
        groups_ = [g for g in FT.GROUPS if g != "context"]
        top_py = ae_int8_top(tfl, Zp, groups_)
        pred = Prediction({"physics_rules": s_r_s}, pr.normalized(Xp), top_py, s_ae_s / tau_ae)
        candidates = branch_evidence(pred, recent_source(pred), alarm_py)
        expl_py = np.where(alarm_py, stable_source(candidates, alarm_py), candidates)
        # build + run C
        exe = os.path.join(FW, "pmdu_test")
        subprocess.run(["gcc", "-O2", "-std=c99", "-Wall", "-o", exe, os.path.join(FW, "test_main.c"),
                        os.path.join(FW, "pmdu_ai.c"), "-lm"], check=True)
        csv = os.path.join(OUT, f"tv_{tag}_c.csv")
        subprocess.run([exe, rp, csv], check=True)
        C = np.loadtxt(csv, delimiter=",", skiprows=1)
        cf = C[:, :FT.N_FEAT]
        rel = np.abs(cf - Xp) / (np.abs(Xp) + 1e-3)
        c_ae, c_hy, c_alarm = C[:, FT.N_FEAT + 1], C[:, FT.N_FEAT + 2], C[:, FT.N_FEAT + 4]
        first_py = int(np.argmax(alarm_py)) if alarm_py.any() else None
        first_c = int(np.argmax(c_alarm > 0)) if (c_alarm > 0).any() else None
        checks[tag] = dict(windows=nw, max_rel_feature_err=float(rel.max()),
                           p999_rel_feature_err=float(np.percentile(rel, 99.9)),
                           ae_score_max_abs_diff=float(np.abs(c_ae - s_ae_s).max()),
                           hybrid_max_abs_diff=float(np.abs(c_hy - hy).max()),
                           alarm_windows_python=int(alarm_py.sum()), alarm_windows_c=int((c_alarm > 0).sum()),
                           alarm_flag_mismatch_windows=int(((c_alarm > 0) != alarm_py).sum()),
                           explanation_mismatch_on_alarm=int((C[alarm_py, FT.N_FEAT + 5].astype(int) != expl_py[alarm_py]).sum()),
                           first_alarm_python_s=None if first_py is None else first_py * 0.1,
                           first_alarm_c_s=None if first_c is None else first_c * 0.1,
                           onset_s=cfg.fault_onset_s)
        print(tag, checks[tag])
        refs[tag] = dict(alarm=alarm_py.astype(np.uint8), explanation=expl_py.astype(np.int8), hybrid=hy.astype(np.float32))
    # Python reference (TFLite INT8 kernels) per window, so the C test can check every alarm flag without TensorFlow
    np.savez_compressed(os.path.join(OUT, "mcu_reference.npz"),
                        **{f"{t}_{k}": v for t, d_ in refs.items() for k, v in d_.items()})
    json.dump(dict(checks=checks, tau_ae_int8=tau_ae, tau_hybrid_int8=tau_h, flash_bytes_est=flash,
                   int8_vs_float_on_calibration=agree),
              open(os.path.join(OUT, "mcu_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
