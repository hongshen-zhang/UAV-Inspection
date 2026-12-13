# Online Task Selection and Execution for UAV Inspection under Workload Uncertainty

The folders `Figure1` through `Figure11` and `Table` follow the paper numbering. Each folder contains the paper figure or table and the code or editable slide used to produce it. `simulation` contains the model, algorithms, fixed scenario inputs and shared plotting utilities. Mission outcomes and timing measurements are generated locally.

## Setup

Use Python 3.12 on macOS or Linux. The simulation uses POSIX file locks. Install Times New Roman for the plots. For Figures 1 and 2, open the PPTX files in PowerPoint or use LibreOffice with `soffice` on the search path. Text placement may vary by exporter.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the commands below from the repository root. To check the installation, run one paired workload realization for all nine methods in a separate folder.

```sh
python Figure4/experiment.py --count 1 --output-dir runtime/check
```

## Reproduction

`experiment.py` writes to `data/` inside the selected folder. `plot.py` reads a full run and writes to `reproduced/`, leaving the paper PDF unchanged. The full sweeps are computationally intensive. Use `--workers N` to parallelize independent missions and `--resume` to continue an interrupted sweep with the same source and settings. Keep the Figure 8 timing run serial.

```sh
python Figure1/plot.py
python Figure2/plot.py
python Figure3/experiment.py
python Figure3/plot.py

for item in Figure4 Figure5 Figure6 Figure7 Figure9 Figure10 Table; do
    python "$item/experiment.py" && python "$item/plot.py"
done

python Figure8/experiment.py
python Figure8/experiment.py --timing
python Figure8/plot.py

python Figure11/experiment.py
python Figure11/experiment.py --detail
python Figure11/plot.py
```

| Folder | Experiment |
| --- | --- |
| Figure1, Figure2 | Inspection scenario and online decision process, supplied as editable slides |
| Figure3 | Macau mission replay with the first nominal seed |
| Figure4 | Workload realizations and weighted completion ratio (WCR) for nine methods |
| Figure5, Figure6 | Time and energy budget sweeps |
| Figure7 | Four ablations under three budget settings |
| Figure8 | Candidate cap, WCR and decision time. Timing uses three warm-ups and 30 paired missions per cap |
| Figure9, Figure10 | Workload uncertainty and workload magnitude |
| Figure11 | MEC frequency sweep and execution shares. `--detail` uses 2.40–2.80 GHz in 0.02 GHz steps and writes to `data/detail/` |
| Table | Table IV, with 95% Student's t intervals calculated from 30 priority-assignment means |

The nominal mission has 20 sites, 1800 s and 360 kJ. The sweeps use 300 paired seeds per setting. Table IV uses ten paired workloads for each priority assignment. `simulation/current/inputs.py` specifies the grids and seeds. To inspect the nominal inputs separately, run `python simulation/generate_nominal_case.py --output generated_case`.

Decision times depend on the hardware and software environment. The IO benchmark uses time-limited MILP solves, so its decisions can vary across runs. The supplied PDFs show the paper results.

Map data © OpenStreetMap contributors, licensed under the [Open Database License](https://www.openstreetmap.org/copyright). The coastline was digitized from a 2025 map of Macau.
