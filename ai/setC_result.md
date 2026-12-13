# Set C: result of the pre-registered final check of v1.3.2

Run once, on 13 December 2026, after the pre-registration (`setC_preregistration.md`, tag `v1.3.2`, commit 146b3f7)
was pushed. Result file: `out/analysis/holdout_v1_3_2_setC.json`. All flights are simulated; nothing here is a
measurement on hardware.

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
| | strict (over all 98) / including faults only ours detects | 25 % / 97 % |
| 4 | ESC oscillation: hybrid vs rules alone, median delay | 24.2 s vs 49.0 s; hybrid earlier on 14/14 (median gain 24.1 s, smallest 10.6 s) |
| 5 | Source at the first warning | 97/98 correct, 1 wrong (sensor drift 84006), 0 uncertain |
| 6 | Pre-onset episodes on faulty flights | 0 |

Per class, all 14 flights detected; median delay: rail degradation 3.0 s, intermittent connector 1.8 s, camera
over-current 13.6 s, ESC oscillation 24.2 s, motor friction 29.2 s, cell resistance rise 33.7 s, sensor drift 75.8 s.

## Reading

* **ER-6 (false alarms).** By the pre-registered criterion, set C supports "at most 1 false alarm per 10 h in
  simulation": no episode in 30 h, one-sided upper bound 0.999 per 10 h. There is no margin: a single episode would
  have failed it. Sets A and B, which were used before, had 5 episodes in 60 h; at that rate a clean 30 h would occur
  about 8 % of the time. Over all 90 h (labelled pooled figure, not the pre-registered claim): 5 episodes, 0.56 per
  10 h, 95 % interval 0.18–1.30. The honest summary is: in simulation the rate is close to the limit and probably
  below it; only bench recordings can settle ER-6.
* **Detection.** Every fault was detected, but 5 only at touchdown (four sensor drift: 84006, 84020, 84027, 84062;
  one cell resistance rise: 84042), so 93/98 before touchdown and 10/14 for sensor drift. This repeats the pattern
  of sets A and B: sensor drift is the weakest class.
* **Earlier than sag-compensated limits (ER-6 clause 3):** 89 % among faults both detect; which reading ER-6 means
  is still to be agreed with the advisor.
* **Value of the autoencoder:** on ESC oscillation the hybrid warned 24 s earlier than the rules alone on every flight,
  as on sets A and B (28/28).

Nothing was changed after this run. The touchdown mask, the source-credit fix and better sensor-drift detection go to
EEE 492 and will be checked on a new set (D).
