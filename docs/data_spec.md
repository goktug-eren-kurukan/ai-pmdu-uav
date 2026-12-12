# PMDU data specification (v0.1, December 2026)

This document defines how bench and flight data are **recorded, labelled and stored**.
The simulator (`ai/pmdu/sim.py`) produces the same fields, so the same code runs on real data.
All numbers are starting values and will be updated when the board and sensors are fixed.

## 1. Raw recording (bench log)

For every 100 ms window the board writes the raw samples and commands to a binary file. A PC tool converts it to CSV/Parquet.

| Field | Unit | Sampling | Source |
|---|---|---|---|
| `v_pack` | V | 5 kHz | pack divider + ADC |
| `i_pack` | A | 5 kHz | shunt / Hall sensor |
| `i_esc_a`, `i_esc_b` | A | 5 kHz | the two monitored ESC branches |
| `i_fc`, `v_fc` | A, V | 5 kHz | 5.2 V flight-controller rail |
| `i_tel` | A | 5 kHz | telemetry rail |
| `i_cam`, `v_cam` | A, V | 5 kHz | buck-boost camera rail |
| `t_board` | °C | 5 kHz (or 10 Hz) | board temperature |
| `t_batt` | °C | 10 Hz | battery temperature (ER-2) |
| `v_tel` | V | 5 kHz | telemetry rail voltage (ER-2) |
| `cmd_a`, `cmd_b`, `cmd_mean`, `cmd_p15` | 0–1 | 50 Hz | motor commands from the flight controller |
| `armed` | 0/1 | 50 Hz | flight controller |

**Motor commands (flight controller → PMDU)** are an open interface decision: fields, rate, timestamps, a validity flag and the behaviour on loss must be agreed. A missing command is never treated as zero; the detector falls back to a model trained without commands.

**Channel limits:** values outside a sensor's range (for example pack current above the 100 A range of ER-1) are flagged as saturated, not clipped silently.

File name: `YYYYMMDD_HHMM_<platform>_<experiment-id>_<repeat>.bin`, with a `.json` metadata file of the same name.

### Metadata (`.json`)
```json
{
  "experiment_id": "E07",
  "platform": "bench | s1000 | quad_4s",
  "pack": {"id": "P03", "cells": 6, "label_capacity_ah": 16.0, "cycles": 41},
  "cam_setpoint_v": 9.0,
  "ambient_c": 18.5,
  "fault": {"type": "esc_friction", "onset_s": 95.0, "ramp_s": 60.0, "severity": "medium",
            "how": "brake belt tightened to 3 N", "branch": "A"},
  "operator": "AEG", "notes": ""
}
```
`fault` is `null` for nominal recordings.

## 2. Labelling

* **Window label:** every window after the onset is `1`, before it `0`. For ramped faults the onset is the start of the ramp.
* **Events:** an alarm event starts when the persisted alarm condition becomes true. A fault counts as detected only by an event that starts at or after its onset; an alarm running from before the onset is a false alarm, not a detection.
* **False-alarm rate:** events on fully nominal recordings divided by their duration; pre-onset alarms on fault runs are reported separately. With zero events, report the one-sided 95 % upper bound 10 × 3.0 / T (T in hours).
* **Onset time** is marked with a button by the person injecting the fault (board GPIO → log), never typed by hand.
* **Class** = `fault.type`: one of the simulator's seven types, or `other`.
* **Train/validation/test splits are made by flight, not by window.** Runs with the same pack on the same day stay in the same set.
* Label file: `labels.csv` (`file, onset_s, type, branch, severity, quality`), `quality` ∈ {ok, doubtful, discard}.

## 3. Fault-injection matrix (bench only, safe)

| Code | Fault | How (proposal) | Severity levels | Repeats |
|---|---|---|---|---|
| E01 | Cell resistance rise | 5–30 mΩ power resistor in series with the pack (switched by relay) | 3 | 5 |
| E02 | ESC oscillation | disturbance in the test ESC's control loop that produces an 8–40 Hz current oscillation, as in the simulator (a 2–8 Hz disturbance on the command is a different case: label it separately) | 3 | 5 |
| E03 | Motor friction | brake / belt on the dynamometer | 3 | 5 |
| E04 | Payload over-current | programmable electronic load on the camera rail | 3 | 5 |
| E05 | Rail degradation | adjustable series resistance / ripple injection on the FC rail | 3 | 5 |
| E06 | Intermittent connector | 5–50 ms MOSFET interruptions at random intervals | 3 | 5 |
| E07 | Sensor drift | slow offset (DAC) added at the ADC input | 3 | 5 |
| N | Nominal | same profiles, no fault, spread over several days and packs | — | ≥ 30 h of test data (zero events in T hours only bound the rate at 30/T per 10 h) |

No faults are injected in propeller flights; flights provide nominal data only (and alignment with the flight-controller logs).

## 4. Telemetry line (board → ground station)

One comma-separated ASCII line per window, in the same order as `ui/index.html`:

`t, v_pack, v_cell_min, i_pack, i_esc_a, i_esc_b, i_fc, v_fc, i_tel, i_cam, t_board, r_pack_mohm, soc, t_rem_s, rules, ae, hybrid, alarm, top_group, top_rule, armed, latched, g0..g8`

* `rules`, `ae`, `hybrid` are divided by their thresholds (1 = alarm level).
* `alarm` is the raw alarm (3 windows above threshold); `latched` is the alarm episode (alarm plus 10 s after it drops). The flight controller acts on `latched`, and ER-6 counts its rising edges.
* `g0..g8` are the autoencoder errors per sub-system, as a percentage of the largest.
* Configuration line (ground → board): `C,cells,cap_ah,cam_v,cam_ilim,tel_ilim,shed,reserve`. The board answers `A,ok` or `A,err,<reason>` and **refuses any change while armed**.
* This line protocol is a first version; detailed design may replace it with a binary frame with CRC.

## 5. Storage

* Raw `.bin` + `.json` files go to the shared drive and are never modified. Processed features go under `features/<version>/` with the feature-code version.
* Each training run writes the model, thresholds and `results.json` to `out/runs/<date>_<git-hash>/`.
