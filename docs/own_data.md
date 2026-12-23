# Running CellLapse on your own time course

A step-by-step walkthrough: from a counts matrix you sequenced at a few time points to
generated cells at the times you did not sequence, with a held-out check.

Everything here uses `celllapse/stack_pipeline.py` and `celllapse/generate_cells.py`. **They run
the recipe of the paper**: the same encoding, the same training budget, the same rule for which
days the SDE is trained between, the same checkpoint and the same way of generating a day. The
model, its losses and its training loops are not re-implemented for this path; the pipeline
imports them from `celllapse/paper/stack_pipeline.py`, the file the paper's results were
produced with, and refuses to run if that file has been changed. `tests/test_paper_recipe.py`
checks that the pipeline and the paper's own training script end with identical weights.

The 138 published folds are **not** used and cannot be: each one's decoder has a fixed output per
gene of its own fold's gene set, and its SDE is fitted to that one time course. Your course is
trained from scratch. Only the frozen Stack-Large encoder is shared, and that is downloaded, not
trained.

---

## The recipe, in one table

| Step | What the paper does, and this pipeline does by default |
| --- | --- |
| Encoder input | **Raw integer counts**, every gene of the object. The encoder applies log1p itself. |
| Encoder context | Stack-Large embeds cells in sets of 256. Cells of the first and last time point go in sets of 128 + 128. Cells of every other time point go in sets of 64 first + 64 last + 128 of their own. A held-out time point never shares a set with another interior time point. Every cell is encoded. Sets are drawn with one fixed random stream (seed 42), as in the paper's later encoding script; a time point with fewer cells than its share of a set is repeated to fill it. |
| Output genes | Genes detected in at least 1% of the **training** cells. Held-out cells do not enter the rule. |
| Adapter + decoder | 40,000 steps, batch 256. |
| Latent SDE | 40,000 steps, batch 128, trained between **adjacent** training time points only. |
| Checkpoint | The one at step 40,000, the paper's rule for every design in which no second time point is withheld for selection. (In the leave-one-day-out folds of its two organoid courses the paper selected the step on a second withheld day; this pipeline does not select.) Held-out time points are scored and never choose anything. |
| Generating a time | Start from the measured cells of the **nearest preceding** training time point (up to 6,000, the same cells for every training seed), 80 Euler-Maruyama steps, **one draw per cell** from the zero-inflated log-normal decoder, not rounded. |
| Labels | None. No cell-type label, target composition or weighting is used anywhere. |
| Seeds | The paper trains every model three times (42, 43, 44) and reports all three. |

---

## 0. What you need first

**Data.** One AnnData file with

* at least **two** sequenced time points, and realistically **three or more**, because a
  time point you hold out is your only check;
* **raw integer counts**, in `.X` or in a layer. This is the only matrix the pipeline reads.
  Normalised, scaled or SCT values will not do, and the pipeline stops if it is given them;
* an `obs` column holding the time point label;
* `var_names` as **human** gene symbols, not Ensembl IDs.

A `.raw` slot and an `obs['organism']` column are ignored: the pipeline hands the encoder an
object it builds itself from the counts.

Step 3 checks all of this for you. Run it before anything else.

At least **500 cells per time point** is comfortable.

**Hardware.** A GPU is used if `torch.cuda.is_available()`; everything falls back to CPU if not.
Encoding is one forward pass per set of 256 cells with the model loaded once: 26,000 cells is
about 200 sets. Training is 40,000 + 40,000 steps: a few hours on one GPU for 26,000 cells and
16,000 genes, and much longer on CPU. For a first look, lower `adapter_steps` and `sde_steps`
and say so when you report the result; the paper's numbers are at 40,000 + 40,000.

**Disk and memory.** 2.6 GB for the encoder, plus the cache: one float32 array of cells x 1,600
and one of cells x output genes (26,000 cells x 16,000 genes is 1.7 GB). `cells_per_timepoint`
caps the number of cells per time point if that is too much.

---

## 1. Install

Use a new environment. The pins are exact, so installing them into an environment you already
work in will move versions under your other projects.

```bash
git clone https://github.com/amwang13/CellLapse.git
cd CellLapse
python3.10 -m venv .venv && . .venv/bin/activate     # or: conda create -n celllapse python=3.10
pip install -r requirements.txt
```

Then torch. The pin in `requirements-train.txt` is the Linux CUDA 12.4 wheel the paper was
produced with, and that is the wrong build on a CPU-only machine, on a different CUDA version,
or on a Mac. Take the install line for your own hardware from
[pytorch.org](https://pytorch.org/get-started/locally/) and run it first; pip then leaves that
torch in place.

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -r requirements-train.txt
```

`requirements-train.txt` also brings `arc-stack`, which supplies the encoder code, and
`torchsde` and `geomloss`, which the SDE and the transport loss need.

Everything here was built and run on Linux with Python 3.10.13. No scheduler, shell command or
machine-specific path is involved: paths inside a config are resolved against the config file,
so a config written on one machine moves with the directory it sits in. macOS should work and
is untested; Windows is untested.

## 2. Fetch the frozen base encoder

```bash
python fetch_base.py
```

2.6 GB from `arcinstitute/Stack-Large` into `./Stack-Large`: `bc_large.ckpt` and
`basecount_1000per_15000max.pkl`. Run it once. `--dest` puts it elsewhere, `--force`
re-downloads. The model is published by the Arc Institute under its own licence; this script
only downloads it.

## 3. Check your object before anything else

```bash
python check_my_data.py mydata.h5ad
```

It reads the file with `h5py`, touches a few thousand values, and prints `BLOCK`, `WARN` or
`OK` for each thing the pipeline needs, then a filled-in config. `--write_config
my_config.yaml` saves that config. It exits 1 if anything is blocking. It does not need
`anndata`, `scanpy` or `torch`.

| Check | What goes wrong without it |
| --- | --- |
| Gene naming | Ensembl IDs match nothing and the encoder stops. **Mouse symbols are the silent one**: matching uppercases both sides, so `Sox2` matches `SOX2`, the run completes, and the embeddings are meaningless. Stack-Large is trained on human cells. |
| Gene overlap | How many of the model's 15,012 genes your object has. A thin overlap gives a thin embedding. |
| Which array holds the counts | Every candidate in `.X` and `.layers` is probed. The counts are the array whose values are non-negative integers. |
| Time column | Candidate `obs` columns and their cells per time point. |
| Time values | The real times are read out of the labels when each label holds exactly one number, so `D0/D6/D13/D36` becomes `0/6/13/36`, not `0/1/2/3`. Check them. |

The config it writes holds out **one** interior time point, the one nearest the middle of the
course, and trains on every other one.

---

## 4. Write the config

Either take the config `check_my_data.py --write_config` wrote, or start from the template:

```bash
python celllapse/stack_pipeline.py --make_config
```

Relative paths inside a config are resolved against **the config file's own directory**.

| Field | What to put |
| --- | --- |
| `input_h5ad` | Path to your AnnData file. |
| `counts_layer` | The layer holding raw integer counts, or `X` if `.X` holds them. |
| `time_column` | The `obs` column with the time point label. |
| `time_points` | Every sequenced time point, `label: real time`, in one unit, counted from the start of the protocol. Uneven spacing is fine. |
| `anchor_days` | The time points the model is trained on. The first and the last time point must be among them. |
| `validate_on` | Time points held out of training and used only to score. Must not overlap `anchor_days`. `[]` trains on everything. |
| `predict_days` | Sequenced labels to generate. |
| `predict_times` | Real times to generate, in the unit of `time_points`, for times you never sequenced. |
| `output_dir` | Where the run writes. |

Every other field of the template is a setting of the paper. Leave them alone unless you have a
reason, and report it if you change one.

### How the times are used

Model time is real time divided by the last time, as in the paper: D0/D3/D14/D21 becomes
0 / 0.143 / 0.667 / 1, and weeks 8/12/20 become 0.4 / 0.6 / 1. Spacing is proportional, not
even. A requested time before the first or after the last sequenced time point is refused:
the method does not extrapolate.

### Two runs, not one

1. **Check.** Hold out one interior time point (`validate_on`), train on the rest, read step 6.
2. **Use.** Set `validate_on: []`, put every sequenced time point in `anchor_days`, give the run
   a new `output_dir`, train again, then generate the times you want. The paper's application
   figures use models trained on every sequenced time point.

Repeat with `seed: 43` and `seed: 44` and keep only what all three models agree on.

## 5. Run it

```bash
python celllapse/stack_pipeline.py --config my_config.yaml
python celllapse/generate_cells.py --config my_config.yaml
```

Five stages run in order, and `--only` runs a subset, for example `--only validate,predict`.

| Stage | What happens | What it writes |
| --- | --- | --- |
| `encode` | Chooses the output genes on the training cells and encodes every cell with the frozen encoder, in the paper's sets. | `cache/stack_emb.npy`, `cache/counts.npy`, `cache/meta.csv` (time point and barcode of every cell), `cache/genes.json` |
| `train` | Trains the adapter and the count decoder on training cells only, 40,000 steps. | `runs/adapter_decoder.pt` |
| `sde` | Trains the latent SDE between adjacent training time points, 40,000 steps. | `runs/sde/sde_step######.pt`, one every `sde_save_every` |
| `validate` | Generates the cells of each held-out time point from its nearest preceding training time point with the checkpoint of the last step, and scores them as the paper does, beside Waddington-OT (step 6). Chooses nothing. | `runs/chosen.json` |
| `predict` | The mean profile of each generated cell at each requested time and at each held-out time point. | `results/predicted.h5ad`, `results/gene_means_by_time.csv`, `results/measured_means.csv`, `results/per_gene_heldout_error.csv` |

`generate_cells.py` then writes the cells themselves; see step 7.

## 6. Read the check before you believe anything

The validate stage scores each held-out time point the way the paper scores a withheld day. It
generates the cells of that time point, exactly as `generate_cells.py` does, and measures how
far they are from the cells sequenced there: the **Wasserstein-1 distance** between the two
populations in 50 principal components fitted on the training time points only, on
log(1 + counts per 10,000) over the output genes, with 1,000 cells per side and 20 draws
(`celllapse/heldout_scoring.py`; fed the paper's archived cells it returns the paper's archived
numbers). Lower is closer. Four populations are scored against the same measured cells:

| Row | What it is | How to read it |
|---|---|---|
| `CellLapse` | The generated cells: one per measured start cell, every cell with the same weight, no cell-type labels (the row `CellLapse_without_composition` of the paper's scorer). | The number you are checking. |
| `Waddington-OT` | The published reference (Schiebinger et al., 2019). It pairs the measured cells of the two flanking training time points by optimal transport and moves each pair along a straight line. Run with the official `wot` package and its defaults, as in the paper (`celllapse/wot_reference.py`). | If it is closer than CellLapse, pairing the two flanking samples already describes this time point at least as well as the model. |
| `start time point, measured cells unchanged` | All measured cells of the time point the generation started from, left as they are. | A control. If CellLapse is not closer than this, generating bought nothing over the start cells on this distance. |
| `measured, other half` | The other half of the cells measured at the held-out time point. | An empirical floor: the distance between two samples of the same population. A method is not expected to go below it. |

There is no pass mark. The stage states which of CellLapse and Waddington-OT is closer, and
`runs/chosen.json` holds every number with its standard deviation over draws, the number of
cells per side and a record of which cells entered which fit. When the two flanking
samples are close in time, pairing their measured cells can already be a sufficient estimate of
the time point between them, as the paper reports for its two organoid courses. What CellLapse
adds is generated cells that are tied to measured start cells, so that outcomes can be grouped
by starting population, and an estimate at any requested time.

Three things change the numbers and are printed when they apply. When the held-out
time point has fewer than 2,000 cells, or its start time point fewer than 1,000, fewer cells per
side are used, and distances from smaller samples are larger and noisier, so compare rows within
a time point, not across time points. A held-out time point with fewer than 100 cells is not
scored, and neither is one whose start time point has fewer than 50 cells. Fewer than 50
directions of variation among the training cells (few genes, few cells) give fewer principal
components. The cells are generated on the CPU, as for the paper, so the check scores exactly
the cells `generate_cells.py` writes.

Waddington-OT needs the `wot` package, which `requirements-train.txt` installs. Without it, or
if it fails on your data, the other three rows are still printed and the reference is reported
as not computed, with the reason. It holds the two flanking time points as dense matrices and
a cells-by-cells transport map: with flanking time points of 9,456 and 5,692 cells over 14,160
genes (a withheld day of the paper's inner ear course) the peak was about 10 GB of memory.

For the other read-outs of the paper (per-gene detection and variance, cell composition,
differential expression), run `generate_cells.py`, which always generates the held-out time
point, and compare those cells with the cells measured there as you would compare two sequenced
samples.

`results/per_gene_heldout_error.csv` carries per-gene numbers. An overall correlation does not
license a claim about any single gene; check that gene in this file before quoting its curve.

## 7. What you get

**`results/generated_cells.h5ad`** (from `generate_cells.py`) is the output to analyse. One
generated cell per measured start cell and requested time:

* `X`: one draw per cell from the count decoder, exact zeros or positive values on the scale of
  counts, **not rounded**, as in the paper. Normalise it as you would counts
  (`sc.pp.normalize_total`, `sc.pp.log1p`), then cluster, annotate and test as for a sequenced
  sample. `layers["rounded"]` holds the same values rounded to integers for tools that need them;
* `obs["time"]`: the requested time; `obs["role"]`: `anchor`, `held_out` or `prediction`;
* `obs["start_time_point"]` and `obs["start_cell"]`: the training time point and the barcode of
  the measured cell each generated cell started from.

For every requested time that was also sequenced, the script prints the median total and the
median number of detected genes per cell next to the measured values.

**`results/predicted.h5ad`** holds the analytic mean of the decoder for each cell. Use it for a
gene's average over time. It has no zeros, so do not cluster it or count detected genes in it.

Quote only `prediction` cells as predictions. `anchor` cells are a reconstruction of a time
point the model was trained on.

## 8. When it stops

| Message | What it means |
| --- | --- |
| `config is missing required fields: [...]` | A required key is absent or empty. |
| `... is the first or last sequenced time point and is not in anchor_days` | Train on both ends and hold out a time point in between. |
| `counts_layer is not integer counts` | Point `counts_layer` at the raw integer matrix. |
| `stack_ckpt not found at ...` | Run `python fetch_base.py`. |
| `celllapse/paper/stack_pipeline.py is not the file the paper used` | That file was edited. Restore it with `git checkout celllapse/paper/stack_pipeline.py`. |
| `validate_on contains [...], which are also anchor_days` | Drop the overlap from one of the two. |
| `time_points [...] absent from obs['...']` | The labels in the config do not match the strings in that column. |
| `anchor_days needs at least 2 time points` | The SDE is trained by carrying one time point's cells onto the next one's. |
| `the gene filter removed every gene` | Lower `min_frac_cells_expressed`. |
| `requested time ... is outside the sequenced range` | The method does not extrapolate. |
| `sde_step0#####.pt missing` | The sde stage did not reach its last step, or `sde_steps` in the config changed since training. |
| `... missing -- run the encode stage first` | A later `--only` stage was run before the one it depends on. |
| `... was made with a different config` | The cache or the model in `output_dir` belongs to another config (other training time points, times, seed or step counts). Rerun from the stage named, or use a new `output_dir`. |
| `... was written by an earlier version of this pipeline` | The run directory predates this version. Rerun in a new `output_dir`. |
| `the time point labels ... do not survive being written to the cache` | Labels such as `01` or `3.0` change when stored as text. Rename them, for example `D01`. |
| `No target genes found in the AnnData object` | Your `var_names` are not human gene symbols, most often Ensembl IDs. |
| `obs has no column '...'` | `time_column` names a column that is not there. |

## 9. What this does not do

* It does not extrapolate past the last sequenced time point.
* It does not transfer a trained model to another dataset. There is no fine-tuning path.
* It does not build your AnnData for you: quality control and doublet removal are yours to do
  first.
* It does not represent proliferation or death: one generated cell per start cell.
* Between two sequenced time points that are far apart, **when** a change happens is weakly
  constrained and can differ between seeds. Train three seeds and report what they share.

---

## What changed in this file's behaviour (December 2026)

Before this version, `stack_pipeline.py --config` ran with settings that were **not** those of
the paper: it gave the encoder log-normalised values restricted to the output genes, encoded a
subsample of 2,000 cells per time point in one joint call, trained 20,000 + 10,000 steps, trained
the SDE on every ordered pair of time points, picked the checkpoint on the held-out time points,
chose the output genes on all cells including held-out ones, and generated every time from the
earliest time point with 600 cells. `generate_cells.py` rounded its main output. Its held-out
check compared mean expression with a straight line between the means of the two flanking time
points and applied a correlation threshold; the check now scores the generated cells by the
Wasserstein-1 distance of the paper, beside Waddington-OT (step 6). All of these now follow the
paper. A run directory made with the old version should be discarded and rerun;
old configs still load (`lognorm_layer` is ignored, `predict_t` keeps its meaning as a fraction
of the way from the first to the last time point).

## Reproducing the paper's own days instead

That is a different path, documented in the README under "Regenerate a day from the published
weights". The paper's scripts are in `celllapse/paper/`, unedited:

* `interp_train_r1.py` and `interp_score2.py` check the md5 of
  `$CELLLAPSE_WORK/code/stack_pipeline.py` against `PIPE_MD5` before they run.
  `fetch_weights.py` places that copy for you, from `celllapse/paper/stack_pipeline.py`.
* Both set `ziln_dir` to `$CELLLAPSE_DATA/differentiation/scripts`. `fetch_weights.py` copies
  `celllapse/ziln_calib_model.py` there when `CELLLAPSE_DATA` is set.
* `encode_modeC.py` writes `emb_modeC_cpu.npy` or `emb_modeC_cuda.npy`; the scorer reads
  `emb_modeC.npy`. Rename the one you made.
* `interp_train_r1.py` trains the SDE only and reuses the adapter and decoder of the earlier
  run of the same fold. To score a published fold you do not need it: `fetch_weights.py`
  downloads the adapter, the decoder and the SDE.
