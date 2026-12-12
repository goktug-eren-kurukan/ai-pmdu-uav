"""Build the reference once and replay raw measurements with the INT8 C code."""
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from pmdu.features import WIN, CMD_PER_WIN

FW = Path(__file__).resolve().parents[1] / "firmware_ref"
SENSORS = ("v_pack", "i_pack", "i_esc_a", "i_esc_b", "i_fc", "v_fc", "i_tel", "i_cam", "v_cam", "t_board")
COMMANDS = ("cmd_a", "cmd_b", "cmd_mean", "cmd_p15")


def compiler():
    if shutil.which("gcc"):
        return ["gcc"]
    if shutil.which("zig"):
        return ["zig", "cc"]
    return None


def build(folder, source=FW / "test_main.c"):
    exe = Path(folder) / "pmdu_test.exe"
    if not compiler():
        raise RuntimeError("Install GCC or Zig to compile the PMDU reference")
    subprocess.run([*compiler(), "-O2", "-std=c99", "-Wall", "-Wextra", "-I", str(FW),
                    str(source), str(FW / "pmdu_ai.c"), "-lm", "-o", str(exe)], check=True)
    return exe


def run(exe, data):
    n = len(data["v_pack"]) // WIN
    with tempfile.TemporaryDirectory() as folder:
        raw, csv = (Path(folder) / name for name in ("flight.bin", "result.csv"))
        with raw.open("wb") as dest:
            np.array([n, data["n_cells"]], np.int32).tofile(dest)
            np.array([data["cam_sp"]], np.float32).tofile(dest)
            for start in range(0, n, 100):
                end = min(start + 100, n)
                parts = [data[key][start*w:end*w].reshape(-1, w)
                         for keys, w in ((SENSORS, WIN), (COMMANDS, CMD_PER_WIN)) for key in keys]
                np.hstack(parts).astype(np.float32, copy=False).tofile(dest)
        subprocess.run([str(exe), str(raw), str(csv)], check=True, capture_output=True)
        return np.loadtxt(csv, delimiter=",", skiprows=1, ndmin=2)
