import numpy as np
import pytest

from scripts.command_timing import COMMANDS, align, measure, transport


def packet_stream(n):
    return {k: np.arange(n, dtype=float) for k in COMMANDS}


@pytest.mark.parametrize("delay", [0, 20, 60, 100])
def test_wait_for_the_actual_command(delay):
    data = packet_stream(15)
    naive, matched, ready = transport(data, delay, 3)
    for key in COMMANDS:
        np.testing.assert_array_equal(naive[key], np.maximum(0, data[key] - delay // 20))
        np.testing.assert_array_equal(matched[key], data[key])
    np.testing.assert_array_equal(ready, [100 + delay, 200 + delay, 300 + delay])


def test_reordered_late_packet_holds_later_frames():
    data = packet_stream(10)
    sent = np.arange(1, 11) * 20
    order = np.r_[1:10, 0]
    received = {k: v[order] for k, v in data.items()}
    arrival = np.r_[sent[1:], 250]
    matched, ready = align(received, sent[order], arrival, 2)
    np.testing.assert_array_equal(matched["cmd_a"], data["cmd_a"])
    np.testing.assert_array_equal(ready, [250, 250])


@pytest.mark.parametrize("sent", [[20, 40, 60, 80], [20, 40, 40, 80, 100], [20, 40, 60, 80, 120]])
def test_missing_or_duplicate_timestamp_is_rejected(sent):
    with pytest.raises(ValueError):
        align(packet_stream(len(sent)), sent, sent, 1)


def test_wall_clock_latency_includes_buffer_and_window_end():
    f = dict(fault="sensor_drift", onset_s=0.04)
    r = measure(f, np.ones(4), 0.5, np.array([160, 260, 360, 460]))
    assert r["delay_s"] == pytest.approx(0.32)
    assert measure(f, np.zeros(4), 0.5, np.arange(4))["start"] is None
