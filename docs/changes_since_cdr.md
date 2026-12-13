# Changes since the Conceptual Design Report (working draft)

Status: draft for the team, not final. Items may still be reverted or added before the Detailed Design Report.
Scope: the diagnostic software, simulation and monitoring interface as of release `v1.3.2`. Hardware choices are not covered here.
All results quoted are from simulated flights.

## Design changes

| Topic | CDR | Now (v1.3.2) | Reason | Needs agreement from |
|---|---|---|---|---|
| Detector | Unsupervised autoencoder; sag-compensated and branch-balance rules only as comparison baselines | Hybrid: 13 physics rules and the INT8 autoencoder, combined as max(rules, AE / tau_AE) | The autoencoder alone raised nominal false alarms in some training runs; the rules alone warned of ESC oscillation about 27 s later. The hybrid had neither problem in simulation | Team, advisor |
| Alarm threshold | High percentile of nominal validation scores | Just above the second-highest of 325 healthy threshold-setting flights (32 h), 5-window smoothing, 3 windows in a row | Expected 0.6 alarms per 10 h; with 25 flights and the highest score the design allowed about 3.8 | Team |
| Source of the alarm | Not specified | Rules attribute each window to a sub-system; the last five windows decide; an AI-led ESC alarm compares both motors with their own last 30 s; a changed label needs five matching windows, otherwise "uncertain" | First-alarm source right in 88/98 flights before, 96/98 after (exploratory, see `ai/source-study.md`, `ai/stable-source.md`) | Team |
| Motor commands from the FC | Context features; protocol to be set in detailed design | Each 20 ms command must carry the end time of its interval; the reference waits for the commands of the same 100 ms frame (`pmdu_step_timed`) | With commands 100 ms late, 30 healthy flights produced 38 false alarms; with timestamp matching, none (`ai/command-timing.md`) | FC link and firmware owners |
| Monitoring interface | Scope to be set in detailed design | Replay and serial views; requested actions shown as ISOLATE REQ / SHED REQ / ADVISE LAND, not confirmed switch states | Board feedback is not defined yet | Load-shedding owner |

## Simulation versus the prototype

The simulator models the DJI S1000 (eight motors) and monitors two opposing ESC branches; the pack current includes all eight motors and the avionics. The prototype in the CDR has two ESC outputs. On the prototype the pack current is the sum of the monitored outputs, so the pack-current rule and the model must be recalibrated, and a two-branch simulation preset should be added before bench tests.

## Requirements at risk

| Requirement | Status in simulation | Open point |
|---|---|---|
| ER-5 (RAM <= 32 kB) | Network 0.4 kB, raw sample buffers 10 kB as int16 (20 kB double-buffered), source-history state 6.2 kB | Measure on the target MCU |
| ER-6 (<= 1 false alarm / 10 h) | Sets A and B (60 h of simulated healthy flights, both already used for choices): 0.83 alarm episodes per 10 h (5 episodes, 4 of 600 flights; 95 % interval 0.27–1.9). An episode is the board's latched alarm. Set C (30 h, never used, pre-registered, run once): 0 episodes, one-sided 95 % bound 0.999 per 10 h, so the pre-registered criterion is met with no margin. All 90 h together: 0.56 per 10 h (0.18–1.30) (`ai/setC_result.md`) | Mask the touchdown transient (EEE 492); bench recordings for thresholds |
| ER-6 (earlier than sag-compensated thresholds in >= 80 % of progressive faults) | Sets A and B: earlier in 44 of 52 faults both detected (85 %); the reference missed 143 more of 196. All three readings (both detected, strict, including misses) are reported for set C | Agree with the advisor which reading ER-6 means |
| ER-7 (remaining time within 10 %) | Met in 20 of 20 simulated discharges with capacity learned from measured channels, 18 of 20 with the exact capacity; the 10 % band is 5–8 s of flight. Errors are mostly over-estimates | Bench discharges with the real current sensor; agree whether an absolute bound in seconds is the better form |
