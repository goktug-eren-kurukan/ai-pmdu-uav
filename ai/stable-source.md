# Keeping the fault name stable (issue #5)

In simulated flight 31064 the source changed 121 times during the first
alarm. The new method reduced that to 16 changes, including moves to and
from “uncertain”. During that event, 23 readings were still wrong and 64
were uncertain. Each reading covers 100 ms.

## What changed

1. Show the first estimate immediately. The warning logic is unchanged.
2. When the AI points to a motor controller (ESC) and neither motor has a
   strong rule, compare each motor to its own history. For each residual and
   oscillation score, compare the five-window average to the median of the
   30 seconds before the alarm, scaled by the median absolute deviation.
   Pick the motor with the largest increase. Keep the previous method if
   there is too little history or almost no variation.
3. Keep the displayed source while at least two of the last five readings
   support it. A new name needs five consecutive matching readings.
   Otherwise show “uncertain” when support falls below two. Start over for
   each alarm. The first four readings of an alarm retain the first estimate.

Simply waiting for five matching readings kept a wrong first answer on
flight 1157. Comparing the motors with their own recent behavior helped
avoid this. The history can already contain a developing fault, and a brief
alarm can end before a correction is possible.

## Results on simulated flights

Each row compares the five-window method from #3 with this experiment.
Counts cover the first new alarm after the fault begins in each flight.
Wrong readings exclude uncertain readings. Changes include uncertainty.

| Flights | Correct first answer | Changes | Wrong readings | Uncertain readings |
| --- | ---: | ---: | ---: | ---: |
| Original 98 | 96 → 98 | 36 → 0 | 36 → 0 | 0 → 0 |
| Second 98 | 96 → 98 | 126 → 17 | 183 → 23 | 0 → 65 |
| Separate 35 | 34 → 35 | 7 → 0 | 5 → 0 | 0 → 0 |

Both sets of 98 helped shape this method. The separate check used seeds
42000–42034, five six-minute flights per fault, after choosing the method.
All three sets use the same simulator. This small check cannot establish
accuracy on hardware. No monitor, firmware or protection code changed.

## Repeat from the ai directory

```sh
python -m pip install -r requirements-replay.txt
python -m scripts.stable_source
python -m pytest -q tests
```

[Counts, correction times and affected flight IDs](out/analysis/stable_source.json)
