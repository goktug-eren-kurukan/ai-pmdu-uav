# Changelog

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
