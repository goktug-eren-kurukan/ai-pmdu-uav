# Changelog

## Unreleased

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
