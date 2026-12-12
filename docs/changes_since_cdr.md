# Changes since the Conceptual Design Report (working draft)

Status: draft for the team, not final. Items may still be reverted or added before the Detailed Design Report.
Scope: the diagnostic software, simulation and monitoring interface as of release `v1.2.0`. Hardware choices are not covered here.
All results quoted are from simulated flights.

## Design changes

| Topic | CDR | Now (v1.2.0) | Reason | Needs agreement from |
|---|---|---|---|---|
| Detector | Unsupervised autoencoder; sag-compensated and branch-balance rules only as comparison baselines | Hybrid: 13 physics rules and the INT8 autoencoder, combined as max(rules, AE / tau_AE) | The autoencoder alone raised nominal false alarms in some training runs; the rules alone warned of ESC oscillation about 27 s later. The hybrid had neither problem in simulation | Team, advisor |
| Alarm threshold | High percentile of nominal validation scores | Highest score on nominal validation flights (zero validation alarms), 5-window smoothing, 3 windows in a row | ER-6 allows at most 1 false alarm per 10 h | Team |
| Source of the alarm | Not specified | Rules attribute each window to a sub-system; the last five windows decide; an AI-led ESC alarm compares both motors with their own last 30 s; a changed label needs five matching windows, otherwise "uncertain" | First-alarm source right in 88/98 flights before, 96/98 after (exploratory, see `ai/source-study.md`, `ai/stable-source.md`) | Team |
| Motor commands from the FC | Context features; protocol to be set in detailed design | Each 20 ms command must carry the end time of its interval; the reference waits for the commands of the same 100 ms frame (`pmdu_step_timed`) | With commands 100 ms late, 30 healthy flights produced 38 false alarms; with timestamp matching, none (`ai/command-timing.md`) | FC link and firmware owners |
| Monitoring interface | Scope to be set in detailed design | Replay and serial views; requested actions shown as ISOLATE REQ / SHED REQ / ADVISE LAND, not confirmed switch states | Board feedback is not defined yet | Load-shedding owner |

## Simulation versus the prototype

The simulator models the DJI S1000 (eight motors) and monitors two opposing ESC branches; the pack current includes all eight motors and the avionics. The prototype in the CDR has two ESC outputs. On the prototype the pack current is the sum of the monitored outputs, so the pack-current rule and the model must be recalibrated, and a two-branch simulation preset should be added before bench tests.

## Requirements at risk

| Requirement | Status in simulation | Open point |
|---|---|---|
| ER-5 (RAM <= 32 kB) | Network 0.4 kB, raw sample buffers 10 kB as int16 (20 kB double-buffered), source-history state 6.2 kB | Measure on the target MCU |
| ER-6 (<= 1 false alarm / 10 h) | Not met on 30 h of held-out simulated flights: 2.0 per 10 h after merging re-triggers (3 of 300 flights) | Set thresholds from many more healthy flights; bench recordings (`ai/holdout.md`) |
| ER-6 (earlier than sag-compensated thresholds in >= 80 % of progressive faults) | Held-out: earlier in 31 of 34 faults both detected (91 %); the reference missed 64 more. Counting only faults both detected out of all 98: 32 % | Agree the definition with the advisor |
| ER-7 (remaining time within 10 %) | Met in 4 of 6 discharges with capacity learning; the learner still uses the simulator's reference current | Learn from measured channels only |
