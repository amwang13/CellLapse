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

Python 3.10 on Linux.

```bash
git clone https://github.com/amwang13/CellLapse.git
cd CellLapse
pip install -r requirements.txt
```

The figure scripts need only the first block of `requirements.txt`. `torch`, `torchsde` and
`geomloss` are for training and generation.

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
| `figures/scripts/` | The scripts that draw the published figures. |
| `figures/specs/` | Layout specs for the four composed figures. |
| `figures/source_data/` | One folder per figure, holding the numbers plotted in it. |
| `figures/rendered/` | The thirteen published figures, PDF and PNG. |
| `figures/figure_map.tsv` | Figure, scripts, spec, parts, source data. |
| `figures/RESULTS/` | Per-fold score tables and cell sets the figure scripts read. |
| `cluster_mirror/` | The 106 intermediate files the figures read, under the paths the scripts name. |
| `results/` | The supplementary tables. See `results/README.md`. |

### Model files

| File | What it does |
| --- | --- |
| `interp_common.py` | Datasets, sequenced days, seeds, the step grid, the fold gene rule. |
| `encode_modeC.py` | Encodes measured cells with the frozen encoder. |
| `stack_pipeline.py` | The Stack encoding pipeline, used unchanged. |
| `interp_train_r1.py` | Trains the adapter, the SDE and the decoder for one fold. |
| `ziln_calib_model.py` | The zero-inflated log-normal count decoder. |
| `interp_score2.py` | Generates a withheld day and computes every read-out in the paper. |

---

## Generate a withheld day

```bash
export CELLLAPSE_DATA=/path/to/prepared/inputs   # AnnData inputs, one per time course
export CELLLAPSE_WORK=/path/to/working/dir       # cache/, runs/ and scores/ are written here
```

The trained folds are on the Hub, so no GPU training run is needed to generate a day.
`fetch_weights.py` downloads a fold and writes it where `celllapse/` looks for it, together
with the SDE step the paper used:

```bash
python fetch_weights.py --list                              # the 138 folds
python fetch_weights.py --course blood_vessel --day 5       # three seeds, ~300 MB
I2_TAG=_r1 python celllapse/interp_score2.py vasc 5 outer
```

`I2_TAG=_r1` selects the directories the published run wrote; without it the scorer looks in
an empty tree. Retraining from the measured data instead needs one GPU run per fold and seed.

---

## Data

Every dataset is public; accessions are in the Data availability statement of the paper. No
primary data are redistributed here.

---

## Notes

- `run_figure.py` and `fetch_weights.py` are the only files written for this release. The
  figure scripts carry the absolute paths of the machine they were run on, and are published
  unedited as the record of how each figure was made; the launcher redirects those paths into
  the checkout.
- Inside `cluster_mirror/`, paths still carry `OrganoDynaSim_v2`, the project's former name,
  and some intermediate tables carry `StackOT`, the model's internal key, in column names.
  The figures and `figures/source_data/` use `CellLapse` throughout.
- Arial is not redistributable and is not included. Point the `FD` variable in
  `v7_compose.py` at your own copy to match the published type; otherwise matplotlib falls
  back to its default sans-serif face.
- Rebuilt figures are not byte-identical to `figures/rendered/`. Figure 3 matches in size and
  differs in about 2% of pixels from sub-pixel text placement. Figures 1 and 4 rebuild every
  panel the code draws, but the published versions also carry hand-drawn schematics
  (Figure 1a, 1b, 4c) that are not in this repository. Figure 2 rebuilds 138 px taller than
  the published version; `v5_spec_fig2.json` is a later revision of that layout.
  `v7_spec_fig3.json` is a reconstruction, verified against the published figure's geometry.

---

## License

MIT. See [LICENSE](LICENSE).
