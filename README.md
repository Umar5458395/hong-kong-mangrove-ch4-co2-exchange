# Hong Kong mangrove sediment CH₄ and CO₂ exchange

This repository contains the Python scripts and input data used to regenerate
Figures 1–5 and Supplementary Figures S1–S4 for the manuscript.

## Setup

All nine scripts were tested from Windows PowerShell in a fresh virtual
environment using Python 3.12.12. From the repository root, install the tested
dependencies into your Python environment:

```bash
python -m pip install -r requirements.txt
```

## Figure inputs

| Figure | Script in `Code/` | Required input |
|---|---|---|
| 1 | `Figure_1.py` | `Data/Figure_1_Data.xlsx` |
| 2 | `Figure_2.py` | `Data/Figure_2_Data.xlsx` |
| 3 | `Figure_3.py` | `Data/Figure_3_Data.xlsx` |
| 4 | `Figure_4.py` | `Data/Figure_4_Data.xlsx` |
| 5 | `Figure_5.py` | `Data/Figure_5_Data.xlsx` |
| S1a and S1b | `Figure_S1a and S1b.py` | Raw JSON files in `Trace data/` |
| S2 | `Figure_S2.py` | `Data/Figure_S2_Data.xlsx` |
| S3 | `Figure_S3.py` | `Data/Figure_S3_Data.xlsx` |
| S4 | `Figure_S4.py` | `Data/Figure_S4_Data.xlsx` |

`Trace data/` contains 29 JSON files. Filenames beginning with `Plot-/` (hyphen) correspond to Campaign 1 (C1; 20 files), whereas filenames beginning with `Plot_/` (underscore) correspond to Campaign 2 (C2; revisit; 9 files). Campaign membership is determined from the filename prefix, not from the JSON notes. The workbook `Combine Data.xlsx/` contains the complete combined study dataset, integrating all chamber deployments and associated environmental variables used in the manuscript analyses, figures, and statistical models.

## Run the scripts

From the repository root, run the commands below using the Python environment
where the dependencies are installed. Keep the quotes around the S1 script
path because its filename contains spaces.

```bash
python Code/Figure_1.py
python Code/Figure_2.py
python Code/Figure_3.py
python Code/Figure_4.py
python Code/Figure_5.py
python "Code/Figure_S1a and S1b.py"
python Code/Figure_S2.py
python Code/Figure_S3.py
python Code/Figure_S4.py
```

Regenerated figures are written to `figure_outputs/`, separately from the
original manuscript TIFFs in the local `Figures/` folder.

## Verification

## Verification

All nine scripts ran successfully on Windows from a freshly extracted
GitHub ZIP and generated the ten expected TIFFs in `figure_outputs/`.
