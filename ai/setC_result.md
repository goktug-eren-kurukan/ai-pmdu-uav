# Set C: result of the pre-registered final check of v1.3.2

Run once, on 13 December 2026, after the pre-registration (`setC_preregistration.md`, tag `v1.3.2`, commit 146b3f7)
was pushed. The [saved flight records](out/analysis/holdout_v1_3_2_setC.json) cover simulated flights only.

**Provenance.** The run used a separate working copy whose git metadata is not the project repository, so the
`git_commit` field in the file (a819d05, dirty) is not meaningful. What identifies the run are the SHA-256 hashes in
`provenance`: all 16 match the table in the pre-registration, i.e. the files of tag `v1.3.2`. Python 3.13.18,
numpy 2.5.3, scipy 1.18.1, gcc 13.3.0.

## Pre-registered figures (INT8 C reference)

| # | Figure | Set C |
| --- | --- | --- |
| 1 | False-alarm episodes on 300 healthy flights (30.0 h) | **0** (0 raw alarm events, 0 flights with an alarm) |
| | Rate, exact 95 % interval, one-sided 95 % upper bound | 0 per 10 h, 0–1.23, **0.999 per 10 h** |
| 2 | Faults detected (episode starting at or after onset) | 98/98 (Wilson 95 %: 96.2–100 %) |
| | Detected before touchdown | **93/98** (88.6–97.8 %) |
| 3 | Earlier than sag-compensated limits: among faults both detect | 25/28 (89 %) |
| | Strict (all flights) / including faults only ours detects | 25/98 (25.5 %) / 95/98 (96.9 %) |
| 4 | ESC oscillation: hybrid vs rules alone, median delay | 24.2 s vs 49.0 s; hybrid earlier on 14/14 (median gain 24.1 s, smallest 10.6 s) |
| 5 | Source at the first warning | 97/98 correct, 1 wrong (sensor drift 84006), 0 uncertain |
| | Source 1 s later | 62 correct, 0 wrong, 0 uncertain among 62 evaluable alarms. The other 36 had ended. |
| 6 | Pre-onset episodes on faulty flights | 0 |

## Detection by fault class

The first episode starting at or after fault onset determines detection and delay.
An airborne detection must start strictly before touchdown. The last column uses only
those airborne detections. Intervals are 95% Wilson intervals for each proportion.

| Fault | Detected (95% CI) | Before touchdown (95% CI) | Median delay (s) | Median before touchdown (s) |
| --- | ---: | ---: | ---: | ---: |
| Cell resistance rise | 14/14 (78.5–100.0%) | 13/14 (68.5–98.7%) | 33.7 | 22.2 |
| ESC oscillation | 14/14 (78.5–100.0%) | 14/14 (78.5–100.0%) | 24.2 | 24.2 |
| Motor friction | 14/14 (78.5–100.0%) | 14/14 (78.5–100.0%) | 29.15 | 29.15 |
| Camera overcurrent | 14/14 (78.5–100.0%) | 14/14 (78.5–100.0%) | 13.6 | 13.6 |
| Rail degradation | 14/14 (78.5–100.0%) | 14/14 (78.5–100.0%) | 3 | 3 |
| Intermittent connector | 14/14 (78.5–100.0%) | 14/14 (78.5–100.0%) | 1.75 | 1.75 |
| Sensor drift | 14/14 (78.5–100.0%) | 10/14 (45.4–88.3%) | 75.8 | 72.35 |
| **All faults** | 98/98 (96.2–100.0%) | 93/98 (88.6–97.8%) | 17.65 | 16.7 |

Five first warnings came 0.2–0.3 s after touchdown. They count only in the full-flight
results. Sensor drift accounts for four of them.

## Source at the first warning and one second later

The [pre-registered check](setC_preregistration.md) uses the first continuous raw
alarm. The [evaluator](scripts/holdout_eval.py#L110-L119) checks its label again ten
100 ms windows later only if that alarm is still active. A held display or a later
alarm cannot supply this second observation.

| Fault | Correct at first warning | Still active at +1 s | Correct among those active | Ended by +1 s |
| --- | ---: | ---: | ---: | ---: |
| Cell resistance rise | 14/14 | 13/14 | 13/13 | 1 |
| ESC oscillation | 14/14 | 7/14 | 7/7 | 7 |
| Motor friction | 14/14 | 10/14 | 10/10 | 4 |
| Camera overcurrent | 14/14 | 14/14 | 14/14 | 0 |
| Rail degradation | 14/14 | 13/14 | 13/13 | 1 |
| Intermittent connector | 14/14 | 0/14 | — | 14 |
| Sensor drift | 13/14 | 5/14 | 5/5 | 9 |
| **All faults** | 97/98 | 62/98 | 62/62 | 36 |

At the first warning, one source was wrong (sensor drift, seed 84006) and none
were uncertain. At +1 s, 62 of 98 flights still had an active first alarm and all
62 labels were correct. The other 36 include the original error and all 14
intermittent connector flights. **62/62 applies only to the alarms that persisted.**
There is no second observation showing that the original error was corrected.

## Reading

* **ER-6 (false alarms).** By the pre-registered criterion, set C supports "at most 1 false alarm per 10 h in
  simulation": no episode in 30 h, one-sided upper bound 0.999 per 10 h. There is no margin: a single episode would
  have failed it. Sets A and B, which were used before, had 5 episodes in 60 h; at that rate a clean 30 h would occur
  about 8 % of the time. Over all 90 h (labelled pooled figure, not the pre-registered claim): 5 episodes, 0.56 per
  10 h, 95 % interval 0.18–1.30. The honest summary is: in simulation the rate is close to the limit and probably
  below it; only bench recordings can settle ER-6.
* **Detection.** Every fault was detected, but 5 only after touchdown (four sensor drift: 84006, 84020, 84027, 84062;
  one cell resistance rise: 84042), so 93/98 before touchdown and 10/14 for sensor drift. This repeats the pattern
  of sets A and B: sensor drift is the weakest class.
* **Earlier than sag-compensated limits (ER-6 clause 3):** 89 % among faults both detect; which reading ER-6 means
  is still to be agreed with the advisor.
* **Value of the autoencoder.** The hybrid warned earlier on all 14 ESC oscillation flights.
  The median paired gain was 24.1 s and the smallest was 10.6 s. The hybrid also warned
  earlier on all 28 ESC oscillation flights in A and B.

The tables above were calculated from the original saved records. The model,
evaluation code and result file are unchanged. The touchdown mask, source-credit fix
and sensor-drift improvements are planned for EEE 492 and a new set (D).
