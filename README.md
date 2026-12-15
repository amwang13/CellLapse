# CellLapse

Generate whole-transcriptome single cells, as counts, for days of a differentiation time
course that were never sequenced.

Model code, the scripts that draw every figure in the paper, and the numbers behind each
figure.

Paper: *CellLapse reconstructs single-cell transcriptomes from sparsely sampled developmental
time courses*.

Trained weights: [huggingface.co/amwang13/CellLapse](https://huggingface.co/amwang13/CellLapse)

<p align="center">
  <img src="figures/rendered/Figure1.png" alt="Days 0, 6 and 21 are sequenced; CellLapse generates the days in between, as counts, for the full output gene set" width="760">
</p>

---

## What it does

CellLapse adds a generative head to the frozen [Stack-Large](https://huggingface.co/arcinstitute/Stack-Large)
encoder:

1. an adapter projects the 1,600-dimensional cell embedding to 60 dimensions,
2. a latent neural SDE carries cells from one sequenced day to the next,
3. a zero-inflated log-normal decoder samples one integer count profile per cell.

The adapter and the SDE hold about 1.2 million parameters. The encoder (217 million) is used
as released and never trained. No cell-type or lineage label is used, so the composition of a
generated day is an output of the model, not an input.

**Full output gene set**: the genes detected in at least 1% of the cells of a fold's training
days. Cells of the withheld day never enter the rule.

**Fold**: one trained model, defined by a time course, a sampling design and a seed. Seeds 42,
43 and 44 were run for every result, giving 138 folds over six time courses: 84 leave-one-day-out
folds on the inner-ear and blood-vessel courses, 18 leave-one-day-out folds on the epicardioid
course, and 36 folds on the four courses held back until the settings were fixed.

---

## Install

Install into a new environment: the pins below are exact, and dropping them into an
environment you already use will move versions under your other work.

```bash
git clone https://github.com/amwang13/CellLapse.git
cd CellLapse
python3.10 -m venv .venv && . .venv/bin/activate     # or: conda create -n celllapse python=3.10
pip install -r requirements.txt
```

That is everything the figures need. Training a new time course or generating cells also needs
`torch`, and the pin in `requirements-train.txt` is the Linux CUDA 12.4 wheel this paper was
produced with, which is the wrong build on a CPU-only machine, on another CUDA version, or on
a Mac. Install torch for your own hardware first, then the rest:

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -r requirements-train.txt
```

Built and run on Linux with Python 3.10.13. Nothing here calls a scheduler, a shell, or a
machine-specific path: the figure launcher redirects the absolute paths the scripts carry into
the checkout, and the pipeline resolves config paths against the config file. macOS should
work and is untested; Windows is untested.

---

## Quick start: redraw a figure

```bash
cd figures/scripts
python run_figure.py fig1_overview.py
```

Everything a run needs is in the repository. A rerun writes its own copies next to the
inputs it read, under `cluster_mirror/` and `figures/`; the published figures in
`figures/rendered/` are never overwritten.

The four main figures are drawn as parts and then composed:

```bash
cd figures/scripts
python run_figure.py v4_parts_runner.py f1 fig1_overview.py
python run_figure.py v7_compose.py ../specs/v7_spec_fig1_ed7.json
```

`figures/figure_map.tsv` gives, for every figure, the scripts, the spec, the part tags in the
order the spec needs them, and the source-data files.

---

## Figures

| Figure | Spec | Scripts |
| --- | --- | --- |
| Figure 1 | `v7_spec_fig1_ed7.json` | `fig1_overview.py` |
| Figure 2 | `v5_spec_fig2.json` | `fig2_bv_showcase.py`, `fig2_bv_showcase_v5.py`, `fig4_pooled_v5.py` |
| Figure 3 | `v7_spec_fig3.json` | `figED_subpopulations.py`, `fig3d_three_courses_v7.py`, `fig6_generators_user_v5.py`, `fig6_systems.py` |
| Figure 4 | `v5_spec_fig4.json` | `fig3_flexible_days.py` (`FLEX_SOURCE=new`), `fig7_transfer_v6.py` via `run_f7_additive.py` |
| Supplementary 1 | single script | `ds133_fig2.py` |
| Supplementary 2 | single script | `fig4_pooled_v5.py` |
| Supplementary 3 | single script | `figED3_v5.py` |
| Supplementary 4 | single script | `figED_subpopulations.py` |
| Supplementary 5 | single script | `figED_firstlast_user.py` |
| Supplementary 6 | single script | `fig3_flexible_days.py` (`FLEX_SOURCE=old`) |
| Supplementary 7 | part, then compose | `fig3_flexible_days.py` (`FLEX_SOURCE=new`, once per `FLEX_READOUT`), then `v5A_compose_S10.py` |
| Supplementary 8 | single script | `fig_supp8_sampling_ablation.py` |
| Supplementary 9 | single script | `fig_supp9_programs.py` |

`fig3_flexible_days.py` reads two environment variables: `FLEX_SOURCE` (`old` or `new`) and
`FLEX_READOUT` (`latent` or `gene`).

---

## Check a number without running anything

`figures/source_data/<Figure>/` holds the numbers plotted in that figure. For example, the
counts printed on Supplementary Figure 9:

```python
import pandas as pd

d = pd.read_csv("figures/source_data/SupplementaryFigure9/"
                "SuppFig9_developmental_programs_source.csv")
pub = d["CellLapse against"].str.contains("OT_CFM|scNODE|PRESCIENT")
ex = d[pub & d["excludes_zero"]]
len(d[pub]), len(ex), (ex["favours"] == "CellLapse").sum()
# (276, 118, 91)
```

---

## Repository layout

| Path | Contents |
| --- | --- |
| `celllapse/` | The model: encoding, training, generation, the count decoder, the scoring code. |
| `figures/scripts/` | 65 files: `run_figure.py`, the 34 reached from a published figure through `figure_map.tsv`, and 30 upstream analyses that wrote intermediate tables or drew earlier versions of a panel. |
| `figures/specs/` | Layout specs for the four composed figures. |
| `figures/source_data/` | One folder per figure, holding the numbers plotted in it. |
| `figures/rendered/` | The thirteen published figures, PDF and PNG. |
| `figures/figure_map.tsv` | Figure, scripts, spec, parts, source data. |
| `figures/RESULTS/` | Per-fold score tables and cell sets the figure scripts read. |
| `cluster_mirror/` | The 106 intermediate files the figures read, under the paths the scripts name. |
| `results/` | The supplementary tables. See `results/README.md`. |
| `docs/own_data.md` | Step-by-step walkthrough for running the pipeline on a new time course. |
| `check_my_data.py` | Checks an `.h5ad` against what the pipeline needs and writes a filled-in config. |
| `fetch_base.py` | Downloads the frozen Stack-Large base encoder, 2.6 GB. |
| `fetch_weights.py` | Downloads published folds from Hugging Face and places them for the scorer. |

### Model files

| File | What it does |
| --- | --- |
| `interp_common.py` | Datasets, sequenced days, seeds, the step grid, the fold gene rule. |
| `encode_modeC.py` | Encodes measured cells with the frozen encoder. |
| `stack_pipeline.py` | End-to-end pipeline for a new time course: encode, train, integrate, validate, predict. See below. |
| `interp_train_r1.py` | Trains the adapter, the SDE and the decoder for one fold. |
| `ziln_calib_model.py` | The zero-inflated log-normal count decoder. |
| `interp_score2.py` | Generates a withheld day and computes every read-out in the paper. |

---

## Generate a withheld day

Nothing in this section is needed to redraw a figure; the figures read only what is already
in the checkout.

```bash
export CELLLAPSE_WORK=/path/to/working/dir   # cache/, runs/ and scores/ live here
export CELLLAPSE_DATA=/path/to/study/dir     # the fixed inputs named below
```

`CELLLAPSE_WORK/cache/<course>/` holds one prepared course, `vasc` or `ie`. It is built from
the public counts of that course and is not redistributed here:

| File | Contents |
| --- | --- |
| `obs.csv` | One row per cell, barcodes in the index, an integer `day` column and the cluster column named for that course in `interp_common.DATASETS`. |
| `genes.json` | The gene symbols of the count matrix, in column order. |
| `counts_csr.npz` | Raw integer counts, cells x genes, written by `scipy.sparse.save_npz` in the row order of `obs.csv`. |
| `day_stats.npz` | `days`, `n`, `mean`, `det`: per sequenced day, the cell count and, for every gene, the mean log1p CP10k value and the fraction of cells it is detected in. |
| `emb_modeC.npy` | The frozen-encoder embedding, cells x 1,600, written by `encode_modeC.py`. |

`encode_modeC.py` is published as it ran and takes the inner-ear course only (`assert DS ==
"ie"`); the blood-vessel embedding was carried over from the earlier round. It reads the
encoder from `CELLLAPSE_DATA/stack_model/`. One read-out, the induction-window panels, also
imports `stack_protocol_model` from `CELLLAPSE_DATA`.

The trained folds are on the Hub, so no GPU training run is needed to generate a day.
`fetch_weights.py` downloads a fold and writes it where `celllapse/` looks for it, together
with the SDE step the paper used and a copy of `stack_pipeline.py` under `CELLLAPSE_WORK/code/`,
whose md5 the scorer checks against `PIPE_MD5` before it will run:

```bash
python fetch_weights.py --list                              # the 138 folds
python fetch_weights.py --course blood_vessel --day 5       # three seeds, ~300 MB
I2_TAG=_r1 python celllapse/interp_score2.py vasc 5 outer
```

`I2_TAG=_r1` selects the directories the published run wrote; without it the scorer looks in
an empty tree. Retraining from the measured data instead needs one GPU run per fold and seed.

---

## Run it on your own time course

**[docs/own_data.md](docs/own_data.md) is the step-by-step walkthrough**: what your AnnData
has to contain, every config field, what each stage writes, how to read the held-out check,
and what each error message means. The short version follows.

The published folds reproduce the days in this paper; they cannot be applied to another
dataset, because the decoder has one output per gene of its own fold's gene set and the SDE
is fitted to that course. A new time course is trained from scratch. `stack_pipeline.py` does
that end to end; run it from its own directory path so that `ziln_calib_model.py`, the decoder
it imports, is found:

```bash
pip install -r requirements-train.txt                 # after torch, see Install above
python fetch_base.py                                  # Stack-Large, 2.6 GB, once
python check_my_data.py mydata.h5ad                   # check the object, get a filled-in config
python celllapse/stack_pipeline.py --make_config      # or write the config from the template
```

`check_my_data.py` reads the file with `h5py`, reports `BLOCK`/`WARN`/`OK` for everything the
pipeline needs, and prints a config with your layers, time column and times already filled in
(`--write_config out.yaml` saves it). Three of the problems it catches are otherwise silent:
a `.raw` in the object makes the encoder read `.raw.X` instead of the arrays the config names;
an `obs['organism']` column not spelled exactly `Homo sapiens` stops the encoder with a message
that does not name the column; and mouse symbols match human ones once both sides are
uppercased, so a mouse object trains to completion on a human-trained encoder and the
embeddings mean nothing.

Fill in the fields the template marks `YOU MUST FILL THESE`: the path to your `.h5ad`, which
layer holds raw counts and which holds log1p(CP10K), the `obs` column with the time point, the
real time of each sequenced point, which points train the SDE (`anchor_days`), which are held
out to score it (`validate_on`), and what to generate (`predict_days`, `predict_t`). Uneven
spacing is handled: times are mapped onto [0, 1] proportionally, so D0/D3/D14/D21 becomes
0 / 0.143 / 0.667 / 1.

```bash
python celllapse/stack_pipeline.py --config stack_config_template.yaml
```

One line the template does not carry has to be added to the config: `ziln_dir: ./celllapse`.
The decoder module sits there, while the pipeline's built-in default looks in
`celllapse/models/`.

The five stages are `encode, train, sde, validate, predict`, and `--only` runs a subset.
Validation scores every SDE checkpoint on the held-out points and picks one; held-out Pearson
at or above `pass_threshold` (0.80) is usable, below `warn_threshold` (0.60) is not. Outputs
land in `<output_dir>/results/`: `predicted.h5ad` with generated cells at each requested time,
`gene_means_by_time.csv`, `measured_means.csv`, and `per_gene_heldout_error.csv`. A time point
listed as an anchor is a training target, and the log labels it as one rather than as a
prediction.

Training is one GPU run per course. Two anchors are the minimum; the frozen encoder is the
part that carries across systems, and nothing else is reused.

---

## Data

Every dataset is public; accessions are in the Data availability statement of the paper. No
primary data are redistributed here.

---

## Notes

- `run_figure.py`, `fetch_weights.py`, `fetch_base.py` and `check_my_data.py` are the only files
  written for this release. The
  figure scripts carry the absolute paths of the machine they were run on, and are published
  unedited as the record of how each figure was made; the launcher redirects those paths into
  the checkout.
- Inside `cluster_mirror/`, paths still carry `OrganoDynaSim_v2`, the project's former name,
  and some intermediate tables carry `StackOT`, the model's internal key, in column names.
  The figures and `figures/source_data/` use `CellLapse` throughout.
- Arial is not redistributable and is not included. The style module and the composer load
  it from the directory it sat in on the machine the paper was produced on, so `run_figure.py`
  substitutes a readable file: your own copy if `CELLLAPSE_FONT_DIR` points at a directory
  holding `arial.ttf`, `arialbd.ttf`, `ariali.ttf` and `arialbi.ttf`, otherwise the DejaVu
  face that ships with matplotlib, registered under the name the scripts ask for. It says on
  stderr which file it used. The stand-in is wider than Arial, so the figure differs from the
  published one and the layout audit each script prints reports `FAIL`, on the font and
  sometimes on labels that then overlap.
- Rebuilt figures are not byte-identical to `figures/rendered/`. Figure 3 matches in size and
  differs in about 2% of pixels from sub-pixel text placement. Figures 1 and 4 rebuild every
  panel the code draws, but the published versions also carry hand-drawn schematics
  (Figure 1a, 1b, 4c) that are not in this repository. Figure 2 rebuilds 138 px taller than
  the published version; `v5_spec_fig2.json` is a later revision of that layout.
  `v7_spec_fig3.json` is a reconstruction, verified against the published figure's geometry.

---

## License

MIT. See [LICENSE](LICENSE).

---

## Acknowledgements

Parts of the code and documentation in this repository were written with Claude Code
(Anthropic).
