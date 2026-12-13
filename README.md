![PMDU — Fault-tolerant power for autonomous UAVs](docs/assets/pmdu-banner.png)

# PMDU: AI-Assisted Fault-Tolerant Power Management and Distribution Unit

Senior design project, Department of Electrical and Electronics Engineering, Gazi University, **group 29**.
Advisor: Assoc. Prof. Dr. Korhan KAYIŞLI.

A power distribution board for autonomous UAVs. It distributes battery power to the motor and avionics channels and cuts short circuits and over-currents in hardware. A small machine-learning model running on the microcontroller detects developing faults early and raises a warning. The AI only advises; it never makes the protection decision.

## Team

Melih ULUBAŞ (team lead), Göktuğ Eren KURUKAN, Yusuf ÇELİK, Ahmet Efe GÜRSOY.

Work is shared across the team; the split of tasks is still evolving as the detailed design progresses.

## Repository layout

| Folder | Contents |
|---|---|
| `ai/` | Virtual vehicle (simulator), feature extraction, detectors, training, INT8 model, C reference for STM32, data-analysis notebook, tests |
| `ui/` | Offline ground station with flight replays and a Web Serial connection to the board |
| `docs/` | Conceptual design report (submitted PDF + LaTeX), detailed design report sections, data specification, ST Edge AI reports, demo video, course guides |
| `firmware/` | STM32 project (starts once the MCU is fixed) |
| `hardware/` | Schematics and PCB files (to be added) |

## Status (December 2026)

- Conceptual Design Report submitted (`docs/cdr/`).
- Detailed Design Report and video due 20 December. Diagnostic-software sections are in `docs/ddr/`.
- No hardware yet. The diagnostic software was developed in simulation and verified for STM32 with ST Edge AI Core (`docs/st_reports/`).
- **All results in `ai/` come from simulated data.** Real data will be recorded on the bench in the spring term (`docs/data_spec.md`).

## Quick start

```bash
cd ai
pip install -r requirements.txt
python -m pytest -q tests        # unit tests and C reference checks (seconds; the C checks need gcc)
```

To rebuild every result of the current release, follow the run order in [`ai/README.md`](ai/README.md#run-order).
It keeps the v1.2 autoencoder (`train_eval --keep-ae out/models_v1_2`); running `train_eval` without that flag
trains a new autoencoder and gives different results.

Open [the ground station](ui/README.md) by launching `ui/index.html` in a browser. Keep the files in `ui/` together. No installation needed.

## Working rules

- `main` always stays in a working state. Make larger changes on a separate branch and open a pull request.
- Do not commit large data files (`*.npz` data sets, raw recordings). They live in the shared drive; the repository holds the code that produces them.
- The measurement format is defined in `docs/data_spec.md`. Update that file first when a new kind of measurement is added.
