# PMDU: AI-Assisted Fault-Tolerant Power Management and Distribution Unit

Senior design project, Department of Electrical and Electronics Engineering, Gazi University, **group 29**.
Advisor: Assoc. Prof. Dr. Korhan KAYIŞLI.

A power distribution board for autonomous UAVs. It distributes battery power to the motor and avionics channels and cuts short circuits and over-currents in hardware. A small machine-learning model running on the microcontroller detects developing faults early and raises a warning. The AI only advises; it never makes the protection decision.

## Team

| Member | Area | Folder |
|---|---|---|
| Melih ULUBAŞ (lead) | Power architecture, MOSFET/eFuse switching, analog stages | `hardware/` |
| Göktuğ Eren KURUKAN | Data pipeline, anomaly model, MCU deployment, data analysis, interface | `ai/`, `ui/` |
| Yusuf ÇELİK | Flight-controller telemetry, load-shedding logic, SITL/HIL | `firmware/` |
| Ahmet Efe GÜRSOY | PCB layout, assembly, laboratory measurements | `hardware/`, measurement data |

## Repository layout

| Folder | Contents |
|---|---|
| `ai/` | Virtual vehicle (simulator), feature extraction, detectors, training, INT8 model, C reference for STM32, data-analysis notebook, tests |
| `ui/` | Ground-station interface (single HTML file): replay mode and Web Serial link to the board |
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
python -m scripts.make_dataset   # ~3 min, 306 simulated flights
python -m scripts.train_eval     # ~7 min, all detectors + INT8 model
python -m pytest -q tests        # unit tests (seconds)
```

Interface: open `ui/index.html` in a browser. No installation needed.

## Working rules

- `main` always stays in a working state. Make larger changes on a separate branch and open a pull request.
- Do not commit large data files (`*.npz` data sets, raw recordings). They live in the shared drive; the repository holds the code that produces them.
- The measurement format is defined in `docs/data_spec.md`. Update that file first when a new kind of measurement is added.
