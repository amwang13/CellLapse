# CellLapse

Code, figure scripts and figure source data for *CellLapse: reconstructing single-cell
transcriptomes from sparsely sampled developmental time courses*.

This release matches the December 9 manuscript. Its thirteen figures hold the same data,
the same panels and the same numbers as the figures in that manuscript; a few titles and
axis labels were reworded for the manuscript after these files were written, so the text on
a figure here is sometimes phrased differently from the text on the same figure there.

CellLapse is a generative module added to the frozen Stack-Large encoder. An adapter projects
the 1,600-dimensional cell embedding to a 60-dimensional latent space, a neural differential
equation carries cells from one sequenced day to the next, and a zero-inflated log-normal
decoder samples one integer count profile per cell for the full output gene set. The adapter
and the differential equation hold about 1.2 million parameters; the encoder (217 million
parameters) is used as released and is never trained. Generation uses no cell-type or lineage
label, so the cell-type composition of a generated day is an output of the model.

The **full output gene set** of a fold is the genes detected in at least 1% of the cells of
that fold's training days. Cells of the withheld day never enter this rule.

## Layout

| Path | Contents |
| --- | --- |
| `celllapse/` | The model: encoding, training, generation, the count decoder and the scoring code. |
| `figures/scripts/` | The scripts that build the published figures and the analyses behind them. |
| `figures/specs/` | Composition specs for the four main figures. |
| `figures/source_data/` | One folder per published figure holding the numbers plotted in it. |
| `figures/rendered/` | The thirteen published figures as PDF and PNG, named as in the manuscript. |
| `figures/figure_map.tsv` | Each published figure, the scripts that build it, its spec, its parts and its source data. |
| `figures/RESULTS/` | Per-fold score tables and cell sets the figure scripts read. |
| `cluster_mirror/` | The remaining inputs, under the paths the scripts name. See *Rebuilding a figure*. |
| `results/` | The tables behind the supplementary tables, described in `results/README.md`. |

## Model

| File | What it does |
| --- | --- |
| `interp_common.py` | Shared constants: datasets, sequenced days, seeds, the step grid, the fold gene rule. |
| `encode_modeC.py` | Encodes measured cells with the frozen Stack-Large encoder. |
| `stack_pipeline.py` | The Stack encoding pipeline as released, used unchanged. |
| `interp_train_r1.py` | Trains the adapter, the latent differential equation and the decoder for one fold. |
| `ziln_calib_model.py` | The zero-inflated log-normal count decoder. |
| `interp_score2.py` | Generates a withheld day and computes every read-out reported in the paper. |

Set two directories before running anything:

```bash
export CELLLAPSE_DATA=/path/to/prepared/inputs   # the AnnData inputs, one per time course
export CELLLAPSE_WORK=/path/to/working/dir       # cache/, runs/ and scores/ are written here
```

One fold is one withheld day of one time course and one seed. Seeds 42, 43 and 44 were run for
every result in the paper, giving 84 folds. The trained adapter, SDE and decoder of every one of
them are published at **https://huggingface.co/amwang13/CellLapse** (9.2 GB), too large to keep
here. The frozen encoder is `arcinstitute/Stack-Large` on the same Hub and is used as released.

## Environment

Python 3.10.13 on Linux. `requirements.txt` pins the versions every published figure was
drawn with. The figure scripts need only the first block of that file; `torch`, `torchsde`
and `geomloss` are for training and generation.

```bash
pip install -r requirements.txt
```

The figures are set in Arial. Arial is not redistributable, so it is not in this repository.
`v7_compose.py` reads `arial.ttf` and `arialbd.ttf` from the directory named in its `FD`
variable; point that at a copy of your own before composing a main figure. The panel scripts
fall back to the default sans-serif face if Arial is not registered with matplotlib.

## Rebuilding a figure

Work from `figures/scripts/`, which is where the scripts expect to be run:

```bash
cd figures/scripts
python run_figure.py fig1_overview.py
```

`run_figure.py` is the only piece of code here that was written for the release. The figure
scripts name the absolute paths of the machine the paper was produced on, because they are
the record of how each published figure was made, and they are kept unedited. The launcher
redirects those two prefixes, for reads and for writes, into the checkout:

```
/u/project/xyang123/amwang/project/BarbaraCell/  ->  cluster_mirror/BarbaraCell/
/u/scratch/a/amwang/                             ->  cluster_mirror/scratch_amwang/
```

`cluster_mirror/` holds the 104 intermediate files the published figures read: per-fold score
tables, the pooled cell sets, the transfer arrays and the two vector parts that no script
draws. Everything a rerun writes is created under the same tree, so `figures/rendered/` is
never touched. `OrganoDynaSim_v2` was this project's internal name before it was renamed
CellLapse; that directory keeps the old name because the scripts resolve paths through it.
For the same reason the intermediate tables still carry `StackOT`, the model's internal key,
in some column names. The published figures and the tables in `figures/source_data/` use
`CellLapse` throughout.

Look a figure up in `figures/figure_map.tsv`. Nine of the thirteen come straight from one
script. The four main figures are composed in two steps:

```bash
cd figures/scripts
python run_figure.py v4_parts_runner.py f1 fig1_overview.py   # one letter-free vector part
python run_figure.py v7_compose.py ../specs/v7_spec_fig1_ed7.json
```

The `parts` column of the map gives the tags a spec needs, in the order the spec lists them.

Two supplementary figure scripts change into the scripts directory of the machine the paper
was produced on before they read anything. `run_figure.py` redirects that too, so they run
from a clone like the rest; run them the same way.

## What a rerun reproduces, and what it does not

Checked from a clone of this repository with the machine the paper was produced on
unreachable, so nothing could be read from it.

Every panel script in `figures/scripts/` runs from a clean clone and draws its panel. The
numbers written beside the panels match `figures/source_data/`.

The files in `figures/rendered/` are the figures as they went into the manuscript. A rerun
of the composition step does not return them byte for byte:

| Figure | A rerun gives |
| --- | --- |
| Figure 3 | The published height, differing in about 2% of pixels: text sits a fraction of a pixel differently in this environment. |
| Figures 1 and 4 | Every panel the code draws, but not the published figure. One step is not in this repository: the authors' hand-drawn schematics replace panels a and b of Figure 1 and panel c of Figure 4 after composition. Figure 4 comes out 221 px shorter. |
| Figure 2 | A figure 138 px taller than the published one. `figures/specs/v5_spec_fig2.json` is a later revision of the layout; the one used for the manuscript was not kept. |
| Supplementary figures | Their panels, from the scripts named in `figures/figure_map.tsv`. |

`figures/specs/v7_spec_fig3.json` is a reconstruction. The layout file used for the
manuscript was overwritten and not kept; this one was rebuilt until the composed figure
matched the published height exactly.

Two figures need an environment switch, which `figures/figure_map.tsv` records.
`fig3_flexible_days.py` reads `FLEX_SOURCE` (`old`, the default, is the earlier head;
`new` is the head the paper reports) and `FLEX_READOUT` (`latent`, the default, or
`gene`). Run it with `FLEX_SOURCE=new` for the Figure 4 part.

Generating a withheld day does not need a GPU run of the training: the trained weights of all
84 folds are on the Hub, and `celllapse/interp_score2.py` loads them. Retraining from the
measured data is reproducible in principle, with public datasets and fixed seeds, but it means
a GPU run per fold and seed.

## Data

Every dataset analyzed in the paper is public, and the accessions are listed in the Data
availability statement of the manuscript. Stack-Large weights are at `arcinstitute/Stack-Large`
on Hugging Face. No primary data are redistributed here.

## License

MIT, see `LICENSE`.
