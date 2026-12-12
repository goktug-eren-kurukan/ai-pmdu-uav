# PMDU demo video: narration script

The video lasts 53 s: title card (5 s), interface replay (41 s), results card (7 s). The lines below are timed to the video and fit when read at a normal pace.

| Time | On screen | Narration |
|---|---|---|
| 0:00–0:05 | Title card | "This is the diagnostic layer of our power management and distribution unit, shown on a simulated flight." |
| 0:05–0:15 | Nominal flight, green NOMINAL | "The board sends one telemetry line every 100 milliseconds. On the left is the fault score, where one means alarm level. In the middle is the battery, and on the right are the five output channels." |
| 0:15–0:20 | "Fault injected" line on the timeline | "At 143 seconds the simulator starts an ESC oscillation that grows slowly over about a minute." |
| 0:20–0:22 | Gauge turns amber, CAUTION | "The autoencoder sees the change first, before any physics rule reacts." |
| 0:22–0:30 | WARNING, ESC B lit, ADVISE LAND | "Nineteen seconds after onset the hybrid detector raises a warning and names ESC B. Because the motor branch is flight-critical, the unit only advises landing. Power is never cut by the AI." |
| 0:30–0:37 | Blue rules line crosses 1 later | "The physics rules alone would reach the alarm level only 25 seconds later. This earlier warning is what the network adds." |
| 0:37–0:46 | Replay continues | "Short circuits and over-currents are still cut by hardware, independently of this software." |
| 0:46–0:53 | Results card | "Over 12.8 hours of simulated test flights, the hybrid caught every fault class with no false alarms, and it fits in 1.6 kilobytes of flash on the STM32. Next we repeat these tests on bench data." |

Recording tips: record the voice in a quiet room, then lay it under the video in any editor (CapCut, Clipchamp, DaVinci Resolve). The section from 0:37 to 0:46 can be cut if the video must be shorter.
