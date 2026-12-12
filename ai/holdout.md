# Held-out check of release v1.2.0

Every earlier result came from flights that also guided our choices: thresholds, rules and the source logic.
This check uses new flights that no method was tuned on. The seed ranges were fixed before the flights
were simulated, and nothing was changed after seeing the results.

* 98 faulty flights, seeds 70000–70097, 14 per fault class, 300–420 s each
* 300 healthy flights, seeds 71000–71299, 360 s each, **30.0 h** in total (the amount named in ER-6)
* Each flight runs through the float Python reference and through the INT8 C reference meant for the MCU

All flights are simulated. The results do not show how the board will behave.

## Results

| Detector | Faults detected | False alarm events in 30 h | Flights with a false alarm | Median warning delay, ESC oscillation |
| --- | ---: | ---: | ---: | ---: |
| Fixed limits (preset) | 51/98 | 521 | 98/300 | 138 s (5/14) |
| Sag-compensated limits (preset) | 34/98 | 33 | 31/300 | 170 s (1/14) |
| Physics rules | 98/98 | 18 | 3/300 | 53.1 s |
| Autoencoder | 98/98 | 33 | 11/300 | 18.4 s |
| Rules + autoencoder (float) | 98/98 | 18 | 3/300 | 21.4 s |
| **Rules + autoencoder, INT8 C** | **98/98** | **18** | **3/300** | **21.6 s** |

The 95 % interval for detecting all 98 flights is 96.2–100 %. On every healthy flight the INT8 C code raised
exactly the same alarms as the float reference, and it detected the same faulty flights. On 13 faulty flights,
almost all ESC oscillation, where the autoencoder term decides, the first warning came at a different time:
within 2 s on 12 of them, but 93 s later on one, where the INT8 model did not reproduce the float model's early
warning. The median warning time is nearly the same (21.6 s against 21.4 s).

### What held up

* **Detection.** The rules, the autoencoder and the hybrid found every new faulty flight. The preset limits
  found about half or less.
* **The autoencoder's contribution.** On ESC oscillation the hybrid warned about 32 s before the rules alone
  (median 21.4 s against 53.1 s). On the earlier test set the gap was 27 s.
* **Source at the first warning.** The C reference named the right source at the first alarm on 96 of 98
  flights. The other two were one ESC oscillation and one motor friction flight. It never showed
  "uncertain" at the first warning. One second later, 61 of the 62 alarms still active were right.
* **Earlier than sag-compensated limits (ER-6).** When both methods warned, the hybrid was earlier in
  31 of 34 flights (91 %). The sag-compensated limits missed 64 faults that the hybrid caught.

### What did not

**False alarms.** The earlier test set had no false alarm in 3 h. Here, 3 of 300 healthy flights raised
alarms: 18 alarm events in 30 h, or 6.0 per 10 h. One flight caused 15 of them by crossing the threshold
again every few seconds. If re-triggers within 10 s count once (the monitor keeps a warning on screen for
10 s; this v1.3.0 rule merged by start time, see `v1.3-calibration.md` for the v1.3.1 episode count), there are 6 events, **2.0 per 10 h** (95 % interval 0.7–4.4). ER-6 asks for at most 1 per 10 h, so
the current thresholds do not meet it, even in simulation.

All 18 events came from the rules side: pack-current residual (15), ESC A residual (2) and voltage dips (1).
The rule scores only just crossed the threshold. The likely cause is how the threshold was set. It is the
highest score seen on 25 healthy validation flights. With that rule, a new healthy flight has roughly a
1 in 26 chance of going higher by chance alone. We observed 1 in 100. Reaching 1 false alarm per 10 h
(about 1 in 100 six-minute flights) needs thresholds set from many more healthy flights, or a margin above
the highest score. Any such change must be checked again on flights it was not tuned on.

The same applies to the bench: healthy recordings are needed to *set* the thresholds, not only to test them.

**Before the fault.** One cell-resistance flight raised 3 alarm events before its fault began (3.1 h of
pre-fault time in total).

## Repeat from the ai directory

```sh
python -m pip install -r requirements-replay.txt
python -m scripts.holdout_eval --workers 2     # about 8 minutes on two cores
python -m scripts.holdout_eval --summary-only  # recompute the tables from the saved flights
```

[All counts, intervals and per-flight alarm times](out/analysis/holdout_v1_2_0.json)
