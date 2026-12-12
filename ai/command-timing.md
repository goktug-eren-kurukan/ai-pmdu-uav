# Matching motor commands to measurements (issue #6)

Late commands can make an ordinary change in motor current look like a fault.
This experiment waits for the commands that belong to each 100 ms measurement
window before running the diagnostic model. Hardware protection is unchanged.

| Added delay | Healthy false alarms, before → matched | Alarms before fault, before → matched | Median warning time after fault, matched |
| --- | ---: | ---: | ---: |
| 0 ms | 0 → 0 | 0 → 0 | 18.865 s |
| 20 ms | 0 → 0 | 0 → 0 | 18.885 s |
| 60 ms | 1 → 0 | 3 → 0 | 18.925 s |
| 100 ms | 38 → 0 | 40 → 0 | 18.965 s |

All 98 simulated fault flights produced a new alarm after onset at every
delay. With matching, every first alarm used the same measurement window as
the baseline. It reached the operator later by the packet delay. The other
30 flights were healthy. Multiple events can occur in one flight.

## What this demonstrates

Each command carries the end time of its 20 ms interval. The receiver first
compares the latest available command with the current readings. At startup
it assumes idle until the first command arrives. The alternative groups five
commands by their original timestamps and waits for the last arrival, including
packets in transit at the end of a flight. It also waits for earlier frames.

We measure warning time from actual fault onset to frame release. The original
stress study counted windows instead. We keep its event definition, including
rounding the onset down to a window index. Early events are identified by
measurement time even when their delivery is delayed.

Perfect timestamps and complete delivery let the receiver reconstruct the
original input. This is a best-case simulation. It shows the cost of waiting
and does not establish a real-time guarantee. Missing or duplicate timestamps
stop this offline test. A real receiver still needs a timeout, clock checks
and a way to report missing data. No firmware code changed.

## Repeat from the ai directory

```sh
python -m pip install -r requirements-replay.txt
python -m scripts.command_timing --workers 3
python -m pytest -q tests
```

Use one worker if memory is limited. [Full results](out/analysis/command_timing.json)
