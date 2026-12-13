# Changelog

## Unreleased

- **Error analysis of the held-out sets** (`ai/scripts/error_analysis.py`, page `ai/out/analysis/error_analysis.html`): the 21 flights of sets A–C where v1.3.2 did not behave as intended, replayed with the INT8 C reference (each replay checked against the saved records), next to 8 reference flights. Four patterns, from simulation only: current-sensor drift below about 3.2 A is mostly seen only at touchdown (in flight 29/29 above, 2/13 below); 14 of the 21 problems come within 1 s after touchdown; wrong ESC branch only on branch A (3/24, 0/18 on B); and, as a post-hoc hypothesis, 3 of 63 healthy flights at 3 °C or below raised an alarm against 1 of 837 warmer ones. Nothing in the model or the held-out results changed.
- DDR draft (`docs/ddr/ddr_goktug.tex`, `ddr_goktug_plan.tex`, preview PDF) updated to v1.3.2: current test-set
  figures, the calibration rule and alarm episodes, the C reference and its RAM, and a new held-out validation
  section with sets A, B and the pre-registered set C. The DDR figures are replaced by the current ones; the old
  energy figure showed the invalid pre-v1.3.1 ER-7 results.

## Set C result · 2026-12-13 (documents only, after tag v1.3.2)

- The pre-registered set C was run once on the files of tag `v1.3.2` (hashes match): 98/98 faults detected, 93/98
  before touchdown, **0 false-alarm episodes in 30 h** of healthy flights (one-sided 95 % bound 0.999 per 10 h: the
  ER-6 criterion is met in simulation with no margin), earlier than sag-compensated limits in 25 of 28 faults both
  detect, hybrid 24 s earlier than the rules on all 14 ESC-oscillation flights, first source right in 97/98.
  Sensor drift stays the weakest class (10/14 before touchdown). Nothing was changed after the run.
  See [`ai/setC_result.md`](ai/setC_result.md).

## v1.3.2 · 2026-12-13

Changes from an independent review before the one-time set-C run. The detection model, thresholds and C reference
are unchanged; the evaluation is stricter and the documents now match the result files.

- **Set C is pre-registered** in [`ai/setC_preregistration.md`](ai/setC_preregistration.md): the command, the frozen
  file hashes, every figure that will be reported and the ER-6 criterion (in 30 h only 0 episodes puts the one-sided
  95 % bound below 1 per 10 h). It is committed before any set-C flight is simulated.
- **`holdout_eval` cannot lose or fake a result:** `--out` and `--release` are required (the old defaults would have
  written over the v1.2.0 result), existing files are never overwritten, set C runs only once, flight records are
  written before the summary, and each output records SHA-256 hashes of the frozen files, the git state and tool
  versions. The `protocol` field now holds the protocol (it held the list of seed sets).
- **Detection is counted on alarm episodes**, like false alarms: an episode already running at onset no longer counts
  as a detection. INT8 and hybrid results are unchanged; the fixed-threshold baseline on set B goes from 59 to 58.
- **New figure: detected before touchdown.** 7 of 195 detections on sets A and B came only at touchdown, 6 of them
  sensor drift: 188/196 are airborne. The touchdown alarms come from a one-window motor-stop spike of the ESC A
  oscillation rule, and the board then names the battery; the documents said ESC A. Both fixes are left for EEE 492.
- **Wording:** sets A and B are called previously used held-out sets, not unseen. The `ai/README.md` results were
  v1.2.0 numbers and now come from `out/results.json` (autoencoder 88/98, hybrid ESC delay 25 s, explanation 98.8 %,
  C sub-system match 801/801, portability). Learning-curve training times match the file.
- Training logs record whether the tree had uncommitted changes; the seed test covers the energy and unit-test seeds.

## v1.3.1 · 2026-12-13

This release fixes issues found in an external review of v1.3.0 and in our own check of the energy estimator.
The detection model and thresholds are unchanged.

### False-alarm counting (ER-6)

- **The board now holds the alarm.** `pmdu_result_t.latched` is set with the alarm and stays set for 10 s after it drops (`PMDU_LATCH`). The flight controller and the monitor use this flag, and ER-6 counts its rising edges (alarm episodes). `pmdu.detectors.latch` is the same rule in Python; tests check both agree in every window.
- Before, the evaluation merged re-triggers by their start times while the monitor held a warning for 10 s after it ended, so the two counted different things. The old docstring said they matched; they did not.
- New count on the 60 h of held-out healthy flights: 5 episodes, 0.83 per 10 h (95 % interval 0.27–1.9); raw alarm events 19; the v1.3.0 count was 7. Every raw alarm and source label is identical to the v1.3.0 runs. The interval still includes rates above 1 per 10 h, so ER-6 is not shown to be met. Set C (seeds 84000–84097, 85000–85299) is reserved for one final run.
- The serial telemetry line now has `latched` after `armed`; the monitor ignores lines in the old format. The replay data was regenerated (only the new column changed).
- `learning_curve` counts episodes the same way.

### Energy estimator (ER-7)

The energy-estimator results were not valid before this release and have been redone.

- **Capacity learning now uses only what the board measures.** Before, the learner read the simulator's true current and true SoC. Now it takes the rested pack voltage before take-off and after a 3-minute ground rest, corrects both for the avionics current, and integrates the measured pack current between them (`pmdu.energy.learn_capacity`). Over 60 learning flights the capacity was within 1 % (mean −0.4 %).
- **Simulator bug found:** the battery loop stopped after two passes, so the simulated SoC was drained by a current 0.3–1.6 % lower than the pack current the sensors report. Any coulomb-counting check was biased by this. `FlightConfig(converge_battery=True)` solves the loop until both agree; the energy evaluation uses it. The default is unchanged, so the anomaly data set and all v1.3.0 detection results reproduce bit for bit.
- **New ER-7 results**, 20 simulated full discharges per case (was 6): remaining time at 20 % SoC within 10 % in 18/20 with the exact capacity, 0/20 with the label capacity of an 8 % aged pack, 20/20 with capacity learned from one or three earlier flights. SoC error at most 0.8 % except with the label capacity (7.2 %). Most errors are over-estimates. The learner's small low bias partly offsets the estimator's over-estimate, so the 20/20 is not a margin to rely on.
- **Sensitivity:** a 1 % capacity error moves the remaining-time error by about 10 points, because only 46–85 s of flight lie between 20 % SoC and the 10 % reserve. `energy_eval` now plots this.
- `FlightConfig(rest_s=...)` adds a ground rest after landing. `energy_eval` writes its figure to `out/figures/` as the README says, and reports signed errors.
- A second take-off on the same pack restarts the remaining-time average and its 20 s warm-up. Before, the old flight's average was shown immediately.
- New tests in `ai/tests/test_energy.py`: the learner works with the simulator's truth removed, needs the ground rest, and rejects small SoC swings; the converged battery drains SoC by the reported current.

### Other

- The main README no longer suggests a `train_eval` run that retrains the autoencoder; it points to the run order in `ai/README.md`.

## v1.3.0 · 2026-12-13

Thresholds were set again from far more healthy data with a new rule, and every training run is now logged.
All results use simulated flights. Details and caveats are in [the v1.3 report](ai/v1.3-calibration.md).

- **Data:** 400 healthy training flights (40 h) and 325 healthy threshold-setting flights (32 h), up from 80 and 25. Every earlier flight keeps its seed, so the original test set is unchanged.
- **Calibration rule:** each threshold now sits just above the second-highest healthy threshold-setting flight. With 325 flights this predicts a 0.61 % chance of an alarm per new healthy flight; 4 of 600 new healthy flights alarmed (0.67 %).
- **Autoencoder:** the v1.2.0 model is kept. A learning curve on 5–40 h of training data showed no gain for this 1,352-parameter model. The INT8 files of retrained models followed their float versions poorly in two of four cases. The INT8 file is byte-identical to the one validated with ST Edge AI Core.
- **Final check on unseen flights** (98 faulty, 30 h healthy, INT8 C code): 97/98 faults detected and 2 false alarm events in 30 h (0.67 per 10 h). Over both held-out sets (60 h healthy): 1.2 per 10 h, still at the ER-6 limit. Both remaining set-B alarms fire at touchdown.
- **Tooling:** `train_eval` logs each run to `ai/out/runs/`, training is deterministic, `export_mcu` stops when the INT8 model drifts from the float model, `holdout_eval --set A|B`, and `learning_curve`.

## v1.2.1 · 2026-12-12

- **Held-out check of v1.2.0** on 98 new faulty flights and 30 h of new healthy flights, run through both the float reference and the INT8 C code. All faults were detected and the C code raised the same alarms as the float reference. The hybrid raised false alarms on 3 of 300 healthy flights, 2.0 per 10 h after merging re-triggers within 10 s, so the thresholds do not yet meet ER-6. See [the held-out report](ai/holdout.md).
- The remaining-time estimate now starts its average current at zero with a bias correction and stays blank for the first 20 s after arming. Before, the spool-up current dominated the average and the monitor showed hours of flight time after take-off. The ER-7 results changed only in the fourth decimal.
- [Changes since the conceptual design](docs/changes_since_cdr.md), a working draft for the team.

## v1.2.0 · 2026-12-12

This release brings the v1.1 fault source study and the v1.2 timing experiments into the PMDU simulation and C reference. All results below use simulated flights. Hardware protection is unchanged.

### What changed

- The monitor now replays seven flights from the INT8 C reference. **Next alert** and **Next change** jump to short warnings and changes in the estimated source. See the [monitor guide](ui/README.md).
- The warning appears immediately. The diagnostic code uses recent evidence to name the source. When readings disagree, the monitor can show **Source uncertain** without highlighting a channel.
- A new optional C function, `pmdu_step_timed`, matches motor commands to measurements from the same 100 ms window. It reports missing, duplicate or invalid inputs before advancing the detector. The existing `pmdu_step` still accepts aligned data.
- GitHub Actions builds the C replay and saves it as the `pmdu-replay` artifact. [Browser checks](ai/tests/check_monitor.py) also cover simulated serial input.

### What the experiments showed

| Question | Result |
| --- | --- |
| Did recent evidence help identify the source? | On the original 98 simulated fault flights, correct first answers rose from 88 to 96 using the last five windows. See the [source study](ai/source-study.md). |
| Did the extra stability check help? | On 35 separate simulated flights, correct first answers rose from 34 to 35. On a difficult earlier flight, the label still changed 16 times. See the [stability study](ai/stable-source.md). |
| What if commands arrive 100 ms late? | On 30 healthy flights, matching timestamps reduced false alarms from 38 to 0. The warning arrived 100 ms later than with no delay. See the [stress test](ai/alarm-stress.md) and [timing study](ai/command-timing.md). |

The studies use the float model. The monitor uses the INT8 C build. The timing experiment assumes complete delivery and accurate clocks. The measurements do not establish performance on a physical board.

### Integration notes

Rebuild callers against the [new C header](ai/firmware_ref/pmdu_ai.h). The history and scratch arrays add 6,000 bytes per stream. Check memory use, execution time, serial communication and clock alignment on the target. See the [C integration guide](ai/firmware_ref/diagnostics.md).
