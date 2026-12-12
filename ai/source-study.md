# Which part caused the alarm? (v1.1, issue #2)

We replayed 98 simulated S1000 fault flights from the test split in commit `9784987`.
Both methods see exactly the same alarms. Only the name shown for the source changes.

When the rules drive the alarm, the current method names the strongest rule now.
The new method gives each of the last five 100 ms windows to its strongest rule.
It adds those scores by source, then picks the largest total. A brief voltage dip
can therefore explain a warning even if the voltage has already recovered.
The first four windows use the current reading, just like the alarm filter.
When the AI drives the alarm, both methods keep the existing answer.

| Measure | Current | Last five windows |
| --- | ---: | ---: |
| Right source at first warning | 88/98 | 96/98 |
| Loose connector at first warning | 6/14 | 14/14 |
| ESC oscillation at first warning | 12/14 | 12/14 |
| Right source after 0.5 s | 76/76 | 76/76 |
| Right source after 1 s | 72/73 | 72/73 |
| First alarms where the source changed | 25/98 | 5/98 |
| First alarms that ever showed the right source | 91/98 | 98/98 |

Only alarms still active at each checkpoint count there. The median time to
the first correct answer was zero for both methods among alarms that reached it.
All eight first answers that improved were loose connectors. No first answer
got worse. The two remaining mistakes were both ESC oscillations.

The original results match the saved counts for first warnings and all active
windows (196,297 correct out of 198,357). The new method was motivated by
errors on these same flights. This is exploratory. No protection logic, firmware or monitor code changed.

## Check on new flights

We repeated the comparison without adjusting the method on 98 new six-minute
flights (seeds 31000?31097, 14 per fault). Correct first answers rose from
87 to 96. Loose connector results went from 5/14 to 14/14. No first answer
got worse. The number of first alarms with a changing label fell from 23 to 4.

One issue remains. On ESC oscillation flight 31064, the new method changed
its answer 121 times during one alarm. It first named the right source after
4.5 seconds. On flight 31022, the first alarm ended without a correct answer.
Test how to show uncertainty in these cases before using the labels in the UI.
New seeds still use the same simulator. Real flight performance is unknown.

## Repeat from the ai directory

```sh
python -m pip install -r requirements-replay.txt
python -m scripts.source_study
python -m scripts.source_study --fresh
python -m pytest -q tests
```

The script reads the saved model and test seeds. It does not retrain anything.
[Results by fault and changed flight seeds](out/analysis/source_study.json)

[Results for new flights](out/analysis/source_study_fresh.json)
