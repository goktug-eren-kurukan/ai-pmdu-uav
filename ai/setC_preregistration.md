# Set C: pre-registered final check of v1.3.2

Written and committed **before** any set-C flight was simulated. Nothing below may change after the run.
All flights are simulated; the result says nothing on its own about a physical board.

## What is run

* Release: v1.3.2, the commit that adds this file. The model, thresholds, rules, C reference and evaluation code are
  frozen at the hashes below (SHA-256 of the files as stored in git, LF line endings). The run records the same hashes
  in its output (`provenance`), so anyone can check that nothing changed.
* Command, run once, from `ai/`:
  `python -m scripts.holdout_eval --set C --out holdout_v1_3_2_setC.json --release v1.3.2`
  The script refuses to overwrite a result and refuses a second set-C run.
* Set C: 98 faulty flights (seeds 84000–84097, 14 per fault class, 300–420 s, random onset, ramp and severity) and
  300 healthy flights of 360 s (seeds 85000–85299, 30.0 h). These seeds were fixed in v1.3.1 and appear nowhere
  else (`tests/test_holdout.py`).
* Not included, decided before the run: the touchdown mask and the source-credit fix (`v1.3-calibration.md`, open
  points). They go to EEE 492 and will be checked on a new set.

## What is reported (all for the INT8 C reference; float detectors as context)

1. **False alarms (ER-6):** alarm episodes on the 300 healthy flights (rising edges of the board's latched flag),
   the rate per 10 h with its exact 95 % Poisson interval and one-sided 95 % upper bound, the raw alarm events, and
   the number of healthy flights with an alarm.
   **Criterion:** set C supports "ER-6 met in simulation" only if the one-sided 95 % upper bound is at most 1 per
   10 h, which in 30 h means **0 episodes**. With 1 or more, the rate and interval are reported and ER-6 stays open.
   Set C is not pooled with sets A and B for this claim; a pooled figure may be shown separately and labelled.
2. **Detection:** faults detected by the first episode that starts at or after onset (an episode already running at
   onset does not count), with the Wilson 95 % interval; and **detected before touchdown** (airborne), which is the
   figure that matters operationally. Both overall and per fault class, with median delay.
3. **Earlier than sag-compensated limits (ER-6 clause 3):** all three readings, none chosen afterwards:
   share earlier among faults both detect; strict share (earlier and both detect, over all 98); share including
   faults only ours detects.
4. **ESC oscillation warning time:** hybrid (INT8 C) versus rules alone, median per flight, and how many flights
   the hybrid warns earlier.
5. **Source at the first warning:** correct, uncertain or wrong; also 1 s later.
6. Pre-onset episodes on faulty flights, reported separately.

## Rules after the run

* The result is reported as it comes out, including if it is worse than sets A and B.
* Any change prompted by it is a new version and is checked on a new set (D), never on set C again.
* If the run fails for a technical reason (crash, missing compiler), it may be repeated with the same files; the
  hashes must match.

## Frozen files

| File | SHA-256 |
| --- | --- |
| `out/models/deploy_params.json` | `a1b5777f3c80c1a1056ef0ae2af9a15b4dd665f79c7cf656438021a05b669485` |
| `out/models/physics_rules.pkl` | `8cc246cdf0b6d01ccac46d567b0deb0d5a34606fcaf40d58ee7d26b76ebee7aa` |
| `out/models/pmdu_ae.keras` | `0022776302265c9a5bb947cfb2d2d6b554fa63afd4e68d9a0f14ea16ff70e12c` |
| `out/models/pmdu_ae_int8.tflite` | `a94eacba6fdd52b900148208623a4b77bdba47a2012f87558c695bcef2b6cf79` |
| `out/results.json` | `ae98be5f8a08ed95dc5e548678c9cbe60bbb014130206fc91b884619eb8c245c` |
| `out/calibration.json` | `f875a2e531a07b98dd48a538f8c824434d0a2cfb9b62ab6c1b1f1e17dd47093e` |
| `out/mcu_check.json` | `713b3b0b6b98b47c6fb4cb65388246e105d194102aa21b526980dfcf09662eb2` |
| `firmware_ref/pmdu_model_data.h` | `ce0cdabbf02f6822c6c03d45c548fa040ad926af7c1c5ec71c7a52ddf4852d1b` |
| `firmware_ref/pmdu_ai.c` | `7b9bc0434ee86b70d5798aabeaef4ad1d194f009bf4b9967534bd59120bfbd94` |
| `firmware_ref/pmdu_ai.h` | `e4d376656428955ba5a140a0e67cf2f31c0b2b9874b829c8e091e49126101eb6` |
| `pmdu/sim.py` | `2be3dc56cc466436258ac3ed8a4ca624ab4e4ee1402c01f420e03a5bc190c3fb` |
| `pmdu/features.py` | `07e3a8cb025510e0190166d7bc9e17b0b08a16a0a953cee2128f8ef972ee29b4` |
| `pmdu/detectors.py` | `08c55930bbf566b34bb5bd06b70d1274238cf7964794bdb121ef787636b61b9e` |
| `scripts/holdout_eval.py` | `81bacab6bcd24df4b03c958a87c42f97604debb2cf433286fdaf2e6b851a7234` |
| `scripts/flight_replay.py` | `825cfe24fd571f618aa7c29ea41575e6c7b2cf6b9b581e5d40228c863c6bf812` |
| `scripts/c_replay.py` | `611335d14352b5884bd4fdd04398ad1802cf98d1fd294fdf953b1c8f5bb3038e` |

Reference figures from sets A and B (already used, so only for comparison): 195/196 detected, 188/196 before
touchdown, 5 episodes in 60 h (0.83 per 10 h, 95 % interval 0.27–1.9), earlier than sag-compensated in 44 of 52
faults both detected, ESC oscillation 28/28 earlier than the rules (median gain 27.5 s).
