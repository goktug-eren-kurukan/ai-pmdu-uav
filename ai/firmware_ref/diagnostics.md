# Using the diagnostic reference

Use one feature state and one alarm state per input stream. Initialize both
before the first window. Keep the states outside a small task stack. The
alarm state now holds 30 seconds of ESC history and a median scratch array
(6,000 bytes for these arrays alone). Rebuild all callers against the new
header. Check the memory budget and the worst alarm-onset execution time
on the target before deployment.

## Source estimate

The INT8 model and alarm threshold are unchanged. The rules assign each
window's score to its winning source. The last five scores decide which
source contributed most. For an AI-led ESC warning with weak individual
rules, the reference compares both motors against the 300 preceding windows
using the median and median absolute deviation. It freezes that reference
for the alarm. With too little history it keeps the original branch logic.

The first label appears immediately. Five matching estimates confirm a new
label. A label with fewer than two votes in a full five-window history is
uncertain until the next confirmation. Always check the alarm flag before
interpreting the source. Never index an array with a negative label.
See [monitor fields](../../ui/README.md).

## Alarm episodes

`result.alarm` is the raw alarm: the hybrid score above its threshold for three
windows. `result.latched` holds an episode: it is set with the alarm and stays
set for `PMDU_LATCH` windows (10 s) after the alarm drops, so a re-trigger
within 10 s continues the same episode. Send `latched` to the flight
controller and the display. ER-6 counts rising edges of `latched` on healthy
flights; `pmdu.detectors.latch` is the same rule in Python and the tests check
that both agree in every window.

## Delayed commands

Use `pmdu_step` for an already aligned window. For timestamped data, retain
the sensor window and call `pmdu_step_timed` with commands from the same
100 ms frame. Each command has the end timestamp of its 20 ms interval and
its actual arrival time. All times use the same monotonic millisecond clock.
Packet order does not matter. Process frames in order and choose the timeout
at the system level. The reference does not implement a transport queue.

| Return | Caller action |
| --- | --- |
| PMDU_READY | Publish the result and move on to the next frame. |
| PMDU_WAITING | Keep the frame. Retry with updated arrivals. |
| PMDU_INVALID | Check for invalid data, timestamps or frame order. |
| PMDU_MISSING | The deadline expired without all five commands. Report the gap. |

Only READY changes the filter state or result. Never publish the previous
result as new data. If a frame is discarded, reset both states before the
next frame. Do not mix timed and untimed inputs in a stream. Waiting is
limited to diagnostics. Hardware protection runs independently.

The tests cover reversed arrival order, timer wrap, missing packets, duplicate
frames, nonfinite commands, and exact label agreement with the Python
method on two simulated flights using the same INT8 evidence. Earlier
float-model experiments are separate from this test.
