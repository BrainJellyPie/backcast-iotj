# BackCast: what published household forecasts give away, and how to stop it

Code of the study. The task: a household device keeps its hourly meter readings and publishes a day-ahead forecast once a day. BackCast recovers the readings from the published forecasts. The guard limits what can be recovered. Data, model weights, results, tables and rendered figures are not shipped; the scripts below regenerate them.

## Layout
| path | content |
|---|---|
| `core.py` | forecasters (DLinear, MLP, PatchTST trained here; Chronos-Bolt-tiny and TTM-r2 with public weights), release rule, Jacobians, iterated smoothing |
| `attack.py`, `common.py` | population prior, shared refiner, the three stages of BackCast, home splits |
| `baselines.py` | 16 compared attacks (all written for this study) |
| `defend.py` | release rules, the guard (`FewNumbers`), attacks that know the rule |
| `run_main.py`, `run_extra.py`, `run_def.py`, `law.py`, `why.py`, `demo.py` | the experiments; each writes one file per setting into `res/` |
| `collect.py`, `reveal.py`, `make_tables.py` | statistics; `make_tables.py` writes `paper_tables.txt`, the source of every number in the text |
| `verify.py`, `verify_theory.py` | independent checks; `docs/theory_notes.md` holds the proofs of the counting law |
| `fig/` | one script per figure (each writes a PDF and a 400 dpi PNG), English captions in `captions.py` |
| `design_tests/` | trials on design homes that led to the final method |
| `DESIGN_FREEZE.md` | what was fixed when, and what was changed later |

## Data (not included)
| name in code | source | homes |
|---|---|---|
| `lcl` | London smart meters, `eeJunCao/London_smart_meter` on Hugging Face | 4,802 (2,366 for design, 2,436 for tests) |
| `goi` | GoiEner, Spain, Zenodo 7362094 | 4,194 |
| `heapo` | HEAPO, Switzerland, Zenodo 15056919 | 861 |
| `iflex` | iFlex, Norway, Zenodo 8248802 | 4,373 |
| `dkheat` | Danish district heat meters, Zenodo 6563114 | 2,577 |

`prep_all.py` turns the four extra sets into hourly arrays (homes x hours, kWh). Place the arrays `lcl_seen.npy` (London design homes), `lcl_new.npy` (held-out London test homes), `goi.npy`, `heapo.npy`, `iflex.npy` and `dkheat.npy` in the parent directory of this folder, or set `BC_DATA`; the code reads `../<name>.npy`. The public weights `amazon/chronos-bolt-tiny` and `ibm-granite/granite-timeseries-ttm-r2` go under `../weights/`, or set `BC_WEIGHTS`.

London is not built by `prep_all.py`, and the raw-to-array step for London is not included here and cannot be reconstructed from this code: supply the two arrays directly. Each is a `float32` array of shape (homes x hours) giving hourly consumption in kWh over a common 364-day, 8,736-hour window, with column `t` the same hour for every home. `lcl_seen.npy` holds the London design homes (used as operator, shadow and validation homes) and `lcl_new.npy` the held-out test homes; the shipped arrays have 2,366 and 2,436 homes and were built from the Hugging Face `eeJunCao/London_smart_meter` dataset resampled to hourly kWh. The home selection and cleaning, and the partition of the homes into the two files, are not scripted here; `common.py` derives the per-seed operator/shadow/validation/victim splits from these two arrays.

## Environment
Python 3, with `torch` (CPU is enough), `numpy`, `pandas` and `scipy`; `chronos-forecasting` and `granite-tsfm` for the two public forecasters; `zstandard` for the GoiEner archive. See `requirements.txt`.

## Run
```
python run_main.py lcl 0 dlinear ours      # BackCast
python run_main.py lcl 0 dlinear base      # compared attacks (add "core" for the shorter list)
python run_extra.py days lcl 0 dlinear     # days | quant | round | miss | black | warm | drift | ablate | context
python run_def.py lcl 1 dlinear none+few   # release rules
python make_tables.py && python verify.py
cd fig && python fig2_leak.py              # any figure
```
Data and weight locations come from `BC_DATA` and `BC_WEIGHTS` (see above), or default to the parent directory. Everything runs on two CPU cores. The experiments write one file per setting into `res/`; `make_tables.py` reads `res/` and writes `paper_tables.txt`; the figure scripts write into `fig/`. These outputs are produced by running the scripts and are not shipped.

## Conditions
The defaults match the paper. Each run publishes `D` = 28 daily forecasts, with the published values rounded to 10 Wh (`q` = 0.01 kWh). The forecaster reads a one-week input window (`L` = 168 h; TTM reads 512 h), and BackCast works in `u = log(x + c)` with `c` = 5% of the home's published level. The recovery is scored over the last `R` = 816 h (34 days) by NMAE, with within-day shape correlation and peak-hour hit rate as secondary metrics.

## Test homes
A test home never appears among the homes that train the forecaster, the prior, the refiner or a compared attack, or that pick a setting. The final method was fixed on London design homes before a test home was opened. Later changes are listed in `DESIGN_FREEZE.md`.
