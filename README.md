# CellLapse

**You sequenced a few days of a differentiation time course. CellLapse writes the days you did not sequence.**

It returns whole-transcriptome single cells that look like sequenced cells, so a generated day goes
straight into the tools you already use: clustering, marker detection, differential expression.

<p align="center">
  <img src="figures/rendered/Figure1.png" alt="Days 0, 6 and 21 are sequenced; CellLapse generates the days in between, as counts, for the full output gene set" width="760">
</p>

Trained weights: [huggingface.co/amwang13/CellLapse](https://huggingface.co/amwang13/CellLapse) ·
Paper: *CellLapse reconstructs single-cell transcriptomes from sparsely sampled developmental time courses* ·
License: MIT

---

## In one screen

| | |
| --- | --- |
| **You give it** | An `.h5ad` with raw counts and a column saying when each cell was collected. Two sequenced time points is the minimum. |
| **You do not give it** | Cell-type labels, lineage labels, marker genes. None are used, so the cell composition of a generated day is an **output**, not something you put in. |
| **You get back** | `generated_cells.h5ad`: generated cells for each time you asked for, as counts with zeros over the full output gene set. Also `predicted.h5ad` (mean expression per gene and time), per-gene tables and a held-out check with a pass/fail number. |
| **It costs** | One GPU training run per time course. Generating days afterwards is cheap. Redrawing the paper's figures needs no GPU and no download. |

### What it is good for

- Asking **when** something starts: the first day a marker becomes detectable, and in which cells.
- Asking **where to put your next sample**: how much of the path a single extra sequenced day recovers.
- Asking **what a population became**: generated cells carry the measured cell they started from.

### What it will not do

- **It does not extrapolate.** It fills in between your sequenced days; it does not go past the last one.
- **A trained model does not transfer.** Each time course is trained from scratch; only the frozen
  encoder carries across. The published weights reproduce the paper's days and cannot be applied to
  your data.
- **It is not a perturbation model.** It is not trained to predict what a knockout or a drug would do.
- **Cell number is conserved.** The training objective matches populations between time points, so
  proliferation and death are not represented.

---

## Three ways to use this repository

### 1. Redraw a figure from the paper — no GPU, no download, nothing to prepare

```bash
git clone https://github.com/amwang13/CellLapse.git
cd CellLapse
python3.10 -m venv .venv && . .venv/bin/activate     # any Python 3.10; or: conda create -n celllapse python=3.10
pip install -r requirements.txt

cd figures/scripts
python run_figure.py fig1_overview.py
```

That takes a few minutes and writes PNG, PDF and SVG to

```
cluster_mirror/BarbaraCell/HANDOFF_20261126/FIGURES/fig1_overview.png
```

The script prints no path of its own. The last line it prints is its layout audit; `LAYOUT_AUDIT
PASS` means no label collided and the font it asked for was found. Everything a run needs is
already in the checkout, each script writes beside the inputs it read, and the published PDFs in
`figures/rendered/` are never overwritten.

### 2. Check a number without running anything

`figures/source_data/<Figure>/` holds the numbers plotted in that figure, one folder per figure:

```python
import pandas as pd

d = pd.read_csv("figures/source_data/SupplementaryFigure9/"
                "SuppFig9_developmental_programs_source.csv")
pub = d["CellLapse against"].str.contains("OT_CFM|scNODE|PRESCIENT")
ex = d[pub & d["excludes_zero"]]
len(d[pub]), len(ex), (ex["favours"] == "CellLapse").sum()
# (276, 118, 91)
```

### 3. Run it on your own time course

**Read [docs/own_data.md](docs/own_data.md) first** — it is the step-by-step walkthrough: what your
AnnData has to contain, every config field, what each stage writes, how to read the held-out check,
and what each error message means. The short version:

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -r requirements-train.txt

python fetch_base.py                              # the frozen Stack-Large encoder, 2.6 GB, once
python check_my_data.py mydata.h5ad --time_column day --write_config my_config.yaml
# open my_config.yaml and fill in the fields it marks
python celllapse/stack_pipeline.py --config my_config.yaml
```

`check_my_data.py` reports `BLOCK` / `WARN` / `OK` for everything the pipeline needs. **Three of the
problems it catches are otherwise silent**, and all three produce a run that finishes and means
nothing:

- a `.raw` inside the object makes the encoder read `.raw.X` instead of the arrays your config names;
- an `obs['organism']` not spelled exactly `Homo sapiens` stops the encoder with a message that does
  not name the column;
- mouse symbols match human ones once both sides are uppercased, so a mouse object trains to
  completion on a human-trained encoder and the embeddings are meaningless.

`--write_config` fills in your layers, time column and times, and the config it writes already
carries `ziln_dir`. If you instead start from the bare template
(`python celllapse/stack_pipeline.py --make_config`), add that one line yourself:
`ziln_dir: ./celllapse`. Without it the run stops with `ziln_calib_model.py not found`.

The five stages are `encode, train, sde, validate, predict`; `--only` runs a subset. Validation
scores every checkpoint on the time points you held out and picks one. **Read that number before you
use anything**: held-out Pearson at or above `0.80` is usable, below `0.60` is not. Outputs land in
`<output_dir>/results/`: `predicted.h5ad`, `gene_means_by_time.csv`, `measured_means.csv`,
`per_gene_heldout_error.csv`.

`predicted.h5ad` holds the decoder's mean profile for every cell and is for average curves: a mean
is positive for every gene in every cell. For the cells themselves, as counts with zeros, run one
more command on the finished run:

```bash
python celllapse/generate_cells.py --config stack_config_template.yaml
```

It draws one profile per cell with the sampler behind the paper's single-cell results and writes
`results/generated_cells.h5ad`: integer counts in `X`, the draws before rounding in
`layers["draw"]`, and `obs["role"]` marking each cell as `anchor`, `held_out` or `prediction`.
Normalise, cluster and test it as you would a sequenced sample.

Uneven spacing is handled — times are mapped onto [0, 1] proportionally, so D0 / D3 / D14 / D21
becomes 0 / 0.143 / 0.667 / 1.

---

## How it works

**[docs/method.md](docs/method.md) is the full account**: why a straight line between two
sequenced days is the wrong prior, every equation the code implements, the two training losses,
the numerical clamps, what each component is worth when you remove it, and the file and symbol
each piece lives in. The short version:

CellLapse puts a small generative head on the frozen
[Stack-Large](https://huggingface.co/arcinstitute/Stack-Large) encoder:

1. an **adapter** projects the 1,600-dimensional cell embedding to 60 dimensions;
2. a **latent neural SDE** carries cells from one sequenced day to the next;
3. a **zero-inflated log-normal decoder** samples one profile per cell on the scale of counts, with exact zeros.

The adapter and the SDE together hold about 1.2 million trainable parameters. The encoder
(217 million) is used as released and never trained.

Two terms used throughout:

- **Full output gene set** — the genes detected in at least 1% of the cells of a fold's training
  days. Cells of the withheld day never enter the rule.
- **Fold** — one trained model, defined by a time course, a sampling design and a seed. Seeds 42, 43
  and 44 were run for every result, giving 138 folds over six time courses: 84 leave-one-day-out
  folds on the inner-ear and blood-vessel courses, 18 on the epicardioid course, and 36 on the four
  courses that were held back until the settings were fixed.

---

## Reference

<details>
<summary><b>Repository layout</b></summary>

| Path | Contents |
| --- | --- |
| `celllapse/` | The model: encoding, training, generation, the count decoder, the scoring code. |
| `figures/scripts/` | 65 Python files: `run_figure.py`, the 34 reached from a published figure through `figure_map.tsv`, and 30 upstream analyses that wrote intermediate tables or drew earlier versions of a panel. |
| `figures/specs/` | Layout specs for the four composed figures. |
| `figures/source_data/` | One folder per figure, holding the numbers plotted in it. |
| `figures/rendered/` | The thirteen published figures, PDF and PNG. |
| `figures/figure_map.tsv` | Figure, scripts, spec, parts, source data. |
| `figures/RESULTS/` | Per-fold score tables and cell sets the figure scripts read. |
| `cluster_mirror/` | The 106 intermediate files the figures read, under the paths the scripts name. |
| `results/` | The supplementary tables. See `results/README.md`. |
| `docs/method.md` | The principle, the equations, the losses and the ablations. |
| `docs/own_data.md` | Step-by-step walkthrough for running the pipeline on a new time course. |
| `check_my_data.py` | Checks an `.h5ad` against what the pipeline needs and writes a filled-in config. |
| `fetch_base.py` | Downloads the frozen Stack-Large base encoder, 2.6 GB. |
| `fetch_weights.py` | Downloads published folds from Hugging Face and places them for the scorer. |

**Model files**

| File | What it does |
| --- | --- |
| `interp_common.py` | Datasets, sequenced days, seeds, the step grid, the fold gene rule. |
| `encode_modeC.py` | Encodes measured cells with the frozen encoder. |
| `stack_pipeline.py` | End-to-end pipeline for a new time course: encode, train, integrate, validate, predict. |
| `interp_train_r1.py` | Trains the adapter, the SDE and the decoder for one fold. |
| `ziln_calib_model.py` | The zero-inflated log-normal count decoder. |
| `interp_score2.py` | Generates a withheld day and computes every read-out in the paper. |

</details>

<details>
<summary><b>Which script draws which figure</b></summary>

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

The four composed figures are drawn as parts and then assembled:

```bash
cd figures/scripts
python run_figure.py v4_parts_runner.py f1 fig1_overview.py
python run_figure.py v7_compose.py ../specs/v7_spec_fig1_ed7.json
```

**Figure numbering**: this snapshot carries the December 2026 arrangement, four main figures and
nine supplementary. The manuscript has since been rearranged and its figures are numbered
differently. The scripts, specs and source data here are the record of how each panel in this
snapshot was made.

</details>

<details>
<summary><b>Regenerate a day from the published weights</b></summary>

Nothing here is needed to redraw a figure; the figures read only what is already in the checkout.

```bash
export CELLLAPSE_WORK=/path/to/working/dir   # cache/, runs/ and scores/ live here
export CELLLAPSE_DATA=/path/to/study/dir     # the fixed inputs named below
```

`CELLLAPSE_WORK/cache/<course>/` holds one prepared course, `vasc` or `ie`. It is built from the
public counts of that course and is not redistributed here:

| File | Contents |
| --- | --- |
| `obs.csv` | One row per cell, barcodes in the index, an integer `day` column and the cluster column named for that course in `interp_common.DATASETS`. |
| `genes.json` | The gene symbols of the count matrix, in column order. |
| `counts_csr.npz` | Raw integer counts, cells x genes, written by `scipy.sparse.save_npz` in the row order of `obs.csv`. |
| `day_stats.npz` | `days`, `n`, `mean`, `det`: per sequenced day, the cell count and, for every gene, the mean log1p CP10k value and the fraction of cells it is detected in. |
| `emb_modeC.npy` | The frozen-encoder embedding, cells x 1,600, written by `encode_modeC.py`. |

```bash
python fetch_weights.py --list                              # the 138 folds
python fetch_weights.py --course blood_vessel --day 5       # three seeds, ~300 MB
I2_TAG=_r1 python celllapse/interp_score2.py vasc 5 outer
```

`I2_TAG=_r1` selects the directories the published run wrote; without it the scorer looks in an
empty tree. `fetch_weights.py` also places a copy of `stack_pipeline.py` under
`CELLLAPSE_WORK/code/`, whose md5 the scorer checks against `PIPE_MD5` before it will run.

`encode_modeC.py` is published as it ran and takes the inner-ear course only (`assert DS == "ie"`);
the blood-vessel embedding was carried over from the earlier round. It reads the encoder from
`CELLLAPSE_DATA/stack_model/`. One read-out, the induction-window panels, also imports
`stack_protocol_model` from `CELLLAPSE_DATA`.

</details>

<details>
<summary><b>Known rough edges — read before you file an issue</b></summary>

- `run_figure.py`, `fetch_weights.py`, `fetch_base.py` and `check_my_data.py` are the only files
  written for this release. The figure scripts carry the absolute paths of the machine they were run
  on and are published unedited as the record of how each figure was made; the launcher redirects
  those paths into the checkout.
- Inside `cluster_mirror/`, paths still carry `OrganoDynaSim_v2`, the project's former name, and
  some intermediate tables carry `StackOT`, the model's internal key, in column names. The figures
  and `figures/source_data/` use `CellLapse` throughout.
- **Arial is not redistributable and is not included.** `run_figure.py` substitutes a readable face:
  your own copy if `CELLLAPSE_FONT_DIR` points at a directory holding `arial.ttf`, `arialbd.ttf`,
  `ariali.ttf` and `arialbi.ttf`, otherwise the DejaVu face that ships with matplotlib, registered
  under the name the scripts ask for. It says on stderr which file it used. The stand-in is wider
  than Arial, so the figure differs from the published one and the layout audit each script prints
  reports `FAIL` on the font, and sometimes on labels that then overlap.
- **Rebuilt figures are not byte-identical** to `figures/rendered/`. Figure 3 matches in size and
  differs in about 2% of pixels from sub-pixel text placement. Figures 1 and 4 rebuild every panel
  the code draws, but the published versions also carry hand-drawn schematics (Figure 1a, 1b, 4c)
  that are not in this repository. Figure 2 rebuilds 138 px taller than the published version;
  `v5_spec_fig2.json` is a later revision of that layout. `v7_spec_fig3.json` is a reconstruction,
  verified against the published figure's geometry.
- Built and run on Linux with Python 3.10.13. Nothing here calls a scheduler, a shell, or a
  machine-specific path. macOS should work and is untested; Windows is untested.
- Install the pins into a **new** environment. They are exact, and dropping them into an environment
  you already use will move versions under your other work.

</details>

---

## Data

Every dataset is public; accessions are in the Data availability statement of the paper. No primary
data are redistributed here.

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgements

Parts of the code and documentation in this repository were written with Claude Code (Anthropic).
