# Training runs

Each folder is one `python -m scripts.train_eval` run: `run.json` holds the data per split, training settings,
epochs, wall time per stage, thresholds and library versions; `history.csv` the loss per epoch (training runs only).
All four runs used the same data: 400 healthy training flights (40.1 h) and 325 healthy threshold-setting flights (32.4 h).

| Run (UTC) | Autoencoder | Calibration rule | AE threshold | Outcome |
| --- | --- | --- | ---: | --- |
| 20261212T211405Z | trained on 40 h, 40 epochs, best val loss 0.1354 | above every calibration flight | 2.70 | One extreme healthy flight (cold, small pack) set the AE threshold; the AE stopped adding early warning. Rule changed. |
| 20261212T212117Z | trained on 40 h, 40 epochs, best val loss 0.1315 | above all but one calibration flight | 0.99 | Float results good, but the INT8 file drifted from the float model (calibration input range missed the +8 clip). |
| 20261212T214106Z | trained on 40 h, 25 epochs, best val loss 0.1373 | above all but one | 1.30 | Not reproducible (TensorFlow ran non-deterministically); INT8 still tracked float poorly (score correlation 0.88). `export_mcu` stopped at the new INT8 check. |
| 20261212T214932Z | **kept** the v1.2.0 autoencoder (trained on 8 h; INT8 file unchanged, MD5 ad6090e1…) | above all but one | 1.17 | **Released as v1.3.** INT8 and float thresholds agree (ratio 1.0003). |

Lessons: the false alarms were a calibration problem, not a training problem. How faithfully the INT8 file follows
the float model changes from one trained model to the next (score correlation 0.70–0.995 in the learning curve), so
every new model must pass the INT8 check in `export_mcu`. Training is now seeded with deterministic TensorFlow ops.
See `../../v1.3-calibration.md` and `../analysis/learning_curve.json`.

The `git_commit` in these four logs is the last commit at the time, not the code that ran: all four ran on
uncommitted changes that were committed later as v1.3.0. Runs from v1.3.2 on also record `git_dirty`.
