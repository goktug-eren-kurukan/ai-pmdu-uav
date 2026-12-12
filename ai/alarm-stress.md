# What happens when motor commands arrive late? (v1.2, issue #1)

The hybrid raised **38 false alarms** with a 100 ms delay in 30 healthy simulated
flights (2.99 hours). Without extra delay, it raised none on those same flights.
At 60 ms it raised one. These are event counts. One flight can have several alarms.

## How many false alarms did each method raise?

| Extra delay | Fixed limits | Rules | AI | Rules + AI |
| --- | ---: | ---: | ---: | ---: |
| None | 19 | 0 | 0 | 0 |
| 20 ms | 19 | 0 | 1 | 0 |
| 60 ms | 19 | 1 | 7 | 1 |
| 100 ms | 19 | 38 | 13 | 38 |

## What happened on the 98 flights with faults?

| Hybrid input | Warnings before the fault | Flights with a new warning after onset | Median delay (s) | Right source at first warning |
| --- | ---: | ---: | ---: | ---: |
| Original | 0 | 98 | 18.80 | 88 |
| Current noise ×2 | 0 | 98 | 18.80 | 89 |
| Current noise ×3 | 0 | 98 | 18.80 | 89 |
| Current noise ×5 | 0 | 98 | 18.20 | 90 |
| Commands 20 ms late | 0 | 98 | 18.85 | 90 |
| Commands 60 ms late | 3 | 98 | 17.60 | 90 |
| Commands 100 ms late | 40 | 98 | 17.50 | 89 |

With many false alarms, a shorter delay can be misleading. An unrelated warning
after the fault also counts as a detection. The AI alone missed one flight at
60 ms. The fixed limits caught 56 of 98 flights in every condition.
Extra pack current noise alone produced no false alarms on healthy flights
for the rules, AI or hybrid. Other sensors were unchanged.

## How to repeat the experiment

Run these commands from the ai directory.

```sh
python -m pip install -r requirements-replay.txt
python -m scripts.alarm_stress
python -m pytest -q tests
```

Each of the 128 simulated S1000 flights uses the same seed across all seven
conditions. The model, current source label method and thresholds come from
`9784987`. The baseline matches the stored per-class results for all four
detectors. Delays are medians among detected flights. False alarms before
faults cover another 3.23 hours and are counted separately.

- Noise changes only the measured pack current before feature extraction.
  The simulator already adds 0.06 A of noise (standard deviation). We add
  independent Gaussian noise with standard deviation 0.06 × √(factor² − 1) A
  after quantization. Each level scales the same random trace per flight.
- Commands arrive at 50 Hz. We shift all four command streams by 1, 3 or 5
  samples, repeating the initial value at startup. The flight itself, the
  arm flag and the measured currents stay fixed.

Next, test whether matching commands to sensor timestamps reduces these alarms.
These simulations do not establish a safe timing limit for real hardware.

[Full results by fault, test seeds and thresholds](out/analysis/alarm_stress.json)
