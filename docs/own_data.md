# Running CellLapse on your own time course

A step-by-step walkthrough: from a counts matrix you sequenced at a few time points to
generated cells at the times you did not sequence, with a held-out check that says whether
the result is usable.

Everything here uses `celllapse/stack_pipeline.py`. The 138 published folds are **not** used
and cannot be: each one's decoder has a fixed output per gene of its own fold's gene set, and
its SDE is fitted to that one time course. Your course is trained from scratch. Only the
frozen Stack-Large base encoder is shared, and that is downloaded, not trained.

---

## 0. What you need first

**Data.** One AnnData file with

* at least **two** sequenced time points, and realistically **three or more**, because the
  points you hold out are your only evidence;
* **raw integer counts** and **log1p(CP10K)** values as two separate arrays, one of which may
  be `.X` and the other a layer. They cannot be the same array: the decoder is a count model,
  the encoder expects log-normalised input, and the pipeline refuses a config that points both
  at the same place;
* an `obs` column holding the time point label;
* `var_names` as **human** gene symbols, not Ensembl IDs;
* no `.raw`, and no `obs['organism']` column unless its value is exactly `Homo sapiens`.

Step 3 checks all of this for you, including the parts that fail silently. Run it before
anything else.

At least **500 cells per time point** is comfortable. Below that the pipeline still runs but
subsamples with replacement and says so.

**Hardware.** A GPU is used if `torch.cuda.is_available()` and everything falls back to CPU
if not, so no GPU is required to finish a run. The encoder's cost is mostly fixed, not per
cell: `extract_embeddings` reloads the 2.5 GB Stack-Large checkpoint on every call, and that
read dominates. Measured on eight cores of a Xeon Gold 6240 at the default
`encode_batch_size: 1`: 2,000 cells x 16,827 genes took **0.3 min** with the checkpoint
already in the page cache, while an earlier first-ever run on the same machine took 10.5 min
because the checkpoint was being read cold over a network filesystem. Budget that first read,
not a per-cell rate. Training follows, at `adapter_steps` plus `sde_steps`, and every SDE
checkpoint is scored on the held-out points; those are the long stages on CPU.

**Disk.** 2.6 GB for the base encoder, plus the cache the pipeline writes: one float32 array of
cells x 1,600 and one of cells x genes. For 8,000 cells and 5,000 genes that is about 210 MB.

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

Other people's AnnData objects are laid out differently from ours, and three of the
differences are silent: the run finishes and the numbers are wrong. Run the checker first.

```bash
python check_my_data.py mydata.h5ad
```

It reads the file with `h5py`, touches a few thousand values, and prints `BLOCK`, `WARN` or
`OK` for each thing the pipeline needs, then a filled-in config you can paste. `--write_config
my_config.yaml` saves that config. It exits 1 if anything is blocking. It does not need
`anndata`, `scanpy` or `torch`, so it runs before the environment is fully set up, and it is
fast on a large object.

What it looks at, and why each one matters:

| Check | What goes wrong without it |
| --- | --- |
| `.raw` present | **Silent.** The encoder prefers `.raw.X` and `.raw.var` over the arrays your config names. Scanpy's standard workflow sets `adata.raw = adata` before scaling, so this is common. Your counts/log-normalised split is then bypassed and nothing says so. Fix: `a.raw = None` and rewrite the file. |
| `obs['organism']` | If the column exists and no cell holds the exact string `Homo sapiens`, the encoder stops with `No Homo sapiens cells found`, which does not name the column. Having the column spelled `human` is worse than not having it. |
| Gene naming | Ensembl IDs match nothing and the encoder stops. **Mouse symbols are the silent one**: matching uppercases both sides, so `Sox2` matches `SOX2`, the run completes, and the embeddings are meaningless. Stack-Large is trained on human cells. |
| Gene overlap | How many of the model's 15,012 genes your object actually has. A thin overlap gives a thin embedding. |
| Which array is which | Every candidate in `.X` and `.layers` is probed for the fraction of non-integer values and its maximum, and the counts and log-normalised arrays are named for you. A z-scored matrix has negatives and is reported as unusable. |
| Time column | Candidate `obs` columns and their cells per time point. Fewer than 500 at a point means subsampling with replacement. |
| Time values | The real times are read out of the labels when each label holds exactly one number, so `D0/D6/D13/D36` becomes `0/6/13/36`, not `0/1/2/3`. Check them; this matters, see the mapping note in step 4. |

The config it writes already carries `ziln_dir`, which the built-in template does not.

---

## 4. Write the config

```bash
python celllapse/stack_pipeline.py --make_config
```

That writes `stack_config_template.yaml`. Relative paths inside the config are resolved
against **the config file's own directory**, not your working directory.

Fill in the fields marked `YOU MUST FILL THESE`:

| Field | What to put |
| --- | --- |
| `input_h5ad` | Path to your AnnData file. |
| `counts_layer` | The layer holding integer counts, or `X` if `.X` is counts. |
| `lognorm_layer` | The layer holding log1p(CP10K), or `X`. Must differ from `counts_layer`. |
| `time_column` | The `obs` column with the time point label. |
| `time_points` | Every sequenced point, `label: real time`. Uneven spacing is fine. |
| `anchor_days` | The points that train the SDE. At least two. |
| `validate_on` | Points held out of training and used to score. Must not overlap `anchor_days`. |
| `predict_days` | Labels to generate. |
| `predict_t` | Raw times in [0, 1] to generate, for times you never sequenced. |
| `output_dir` | Where the run writes. |

Add **one line the template does not carry**:

```yaml
ziln_dir: ./celllapse
```

The decoder module `ziln_calib_model.py` sits in `celllapse/`, while the pipeline's built-in
default looks for it in `celllapse/models/`. Without this line the run stops immediately with
`ERROR: ziln_calib_model.py not found in ziln_dir=...`.

### How the times are mapped

`time_points` are placed on t in [0, 1] **proportionally**, not evenly. D0/D3/D14/D21 becomes
0 / 0.143 / 0.667 / 1. The SDE is only defined between the first and last anchor; asking for a
`predict_t` outside [0, 1] is refused.

### Choosing anchors and held-out points

Every ordered pair of anchors becomes a transport problem, so more anchors constrain the path
more tightly. A point listed as an anchor is a training target: scoring it measures
memorisation, and the pipeline refuses a config where `validate_on` overlaps `anchor_days`.
Setting `validate_on: []` is allowed and makes the run print, in capitals, that nothing was
validated.

### The defaults worth knowing

`cells_per_timepoint: 2000` subsamples each point. `min_frac_cells_expressed: 0.01` drops
genes detected in under 1% of sampled cells, which sets the decoder's size and therefore the
training cost. `adapter_steps: 20000` and `sde_steps: 10000` are between the short and long
budgets used in the paper (6,000 / 40,000 and 2,000 / 30,000). `pass_threshold: 0.80` and
`warn_threshold: 0.60` are the held-out thresholds read out in step 6.

## 5. Run it

```bash
python celllapse/stack_pipeline.py --config stack_config_template.yaml
```

Five stages run in order, and `--only` runs a subset, for example
`--only validate,predict` after a training run.

| Stage | What happens | What it writes |
| --- | --- | --- |
| `encode` | Subsamples, filters genes, runs the frozen encoder once over all cells. | `cache/stack_emb.npy`, `cache/counts.npy`, `cache/meta.csv`, `cache/genes.json` |
| `train` | Trains the adapter and the ZILN decoder on anchor cells only. | `runs/adapter_decoder.pt` |
| `sde` | Trains the latent SDE by Sinkhorn transport between anchor pairs. | `runs/sde/sde_step######.pt`, one every `sde_save_every` |
| `validate` | Scores every SDE checkpoint on the held-out points and picks one. | `runs/chosen.json`, `results/per_gene_heldout_error.csv` |
| `predict` | Generates the mean profile of each cell at each requested time from the chosen checkpoint. | `results/predicted.h5ad`, `results/gene_means_by_time.csv`, `results/measured_means.csv` |

The encode stage checks your two layers and warns rather than guesses: it reports the
fraction of non-integer values in `counts_layer`, and the maximum of `lognorm_layer`, and says
so if either looks like the wrong array. SCT or scran residuals look like counts and are not;
the decoder would be misfit on them.

A real encode run on a small object looks like this:

```
Stack-BASCOT pipeline | stages: ['encode']
  device: cpu
  time points ['D0', 'D6', 'D13', 'D36'] -> t [0.0, 0.1667, 0.3611, 1.0]
  SDE anchors: ['D0', 'D36']   held out: ['D6', 'D13']

=== ENCODE (frozen Stack-Large base) ===
  counts_layer='counts': 0.0% non-integer values
  lognorm_layer='X': max=5.55
  WARNING: D0 has only 150 cells (<500); subsampling is with replacement so its
  training cells will be largely duplicated.
  gene filter: 1500 -> 1500 genes (detected in >= 1.0% of sampled cells).
  encoding 600 cells x 1500 genes
'organism' column not found, assuming all cells are valid
  embeddings (600, 1600) in 10.5 min
  cached -> .../run_cpu/cache

DONE. outputs in .../run_cpu
```

Two lines there are worth recognising. The `t` values are the proportional mapping, not an
even spread. And the unindented `'organism' column not found` comes from inside the encoder,
not from this pipeline; it is the harmless case. The one to worry about is the opposite,
an `organism` column that exists and is spelled something other than `Homo sapiens`, which
stops the run instead.

## 6. Read the validation before you believe anything

The validate stage is the part that decides whether your run is usable.

* It scores on **dynamic genes** only: those whose log1p mean moves across the sequenced
  points. An all-gene correlation is reported alongside but is inflated by the many genes that
  barely change and therefore agree trivially. The checkpoint is chosen on the dynamic subset.
* It computes a **linear interpolation between the bracketing anchors** as the comparator:
  no model, no training. A held-out point on a smooth trajectory sits close to the midpoint of
  its neighbours, so this is a strong comparator, and a correlation of 0.98 can mean nothing
  without it.
* Held-out Pearson at or above `pass_threshold` (0.80) is usable; between that and
  `warn_threshold` (0.60) read trends only; below, do not use.

On the authors' own acceptance run the model won on the all-gene correlation (0.985 vs 0.978)
and **lost** on per-gene accuracy (median relative error 0.300 vs 0.267, and 18% of genes
worse than their own dynamic range versus 0% for the comparator), beating the comparator on
39% of genes. Expect to have to check this for your own course rather than assume it.

`results/per_gene_heldout_error.csv` carries the per-gene numbers. An overall correlation does
not license a claim about any single gene; check that gene in this file before quoting its
curve.

## 7. What you get

`results/predicted.h5ad` holds one mean profile per generated cell, `obs["t"]` giving the time
each was generated at, `var` the gene set the run used. Values are the analytic ZILN mean,
clamped at 200 counts per gene. Use it for a gene's average over time. It has no zeros, so do
not cluster it or count detected genes in it. `uns["stack_pipeline"]` records the time mapping,
the anchors, the held-out points, the seed and which SDE checkpoint produced them.

For cells to analyse as a sequenced sample, run `python celllapse/generate_cells.py --config
<your config>` after the pipeline has finished. It reuses the cache, the trained adapter and
decoder and the checkpoint the validate stage chose, draws one zero-inflated log-normal profile
per cell, and writes `results/generated_cells.h5ad`: integer counts in `X` (each draw rounded to
the nearest integer), the unrounded draws in `layers["draw"]`, and `obs["role"]` set to
`anchor`, `held_out` or `prediction`. For every requested time that was also sequenced it
prints the median total count and the median number of detected genes per cell next to the
measured values, and the mean per-gene difference in detection fraction.

In the run log every requested time is labelled: a time that coincides with an anchor is
flagged `ANCHOR - a training target, not a prediction`, a held-out point is flagged
`HELD-OUT validation point`, and a time with no measurement is flagged as the prediction.
Quote the third kind as a prediction; the first is not one.

## 8. When it stops

| Message | What it means |
| --- | --- |
| `config is missing required fields: [...]` | One of the ten required keys is absent or empty. |
| `ziln_calib_model.py not found in ziln_dir=...` | Add `ziln_dir: ./celllapse`, see step 4. |
| `stack_ckpt not found at ...` | Run `python fetch_base.py`. |
| `counts_layer and lognorm_layer both point at '...'` | They must be two different arrays. |
| `validate_on contains [...], which are also anchor_days` | Drop the overlap from one of the two. |
| `time_points [...] absent from obs['...']` | The labels in the config do not match the strings in that column. |
| `anchor_days needs at least 2 time points` | The SDE is trained by transporting one anchor onto another. |
| `the gene filter removed every gene` | Lower `min_frac_cells_expressed`. |
| `requested t=... is outside [0,1]` | The SDE was only trained between the first and last anchor. |
| `... missing -- run the encode stage first` | A later `--only` stage was run before the one it depends on. |
| `No Homo sapiens cells found in the file` | Raised inside the encoder, not by this pipeline. Your `obs` has an `organism` column whose values are not the exact string `Homo sapiens`. Drop the column or fix the spelling. |
| `No target genes found in the AnnData object` | Your `var_names` are not human gene symbols, most often Ensembl IDs. |
| `obs has no column '...'` | `time_column` names a column that is not there; the message lists the first twenty that are. |

## 9. What this does not do

* It does not extrapolate past the last anchor; t is clamped to the trained interval.
* It does not transfer a trained fold to another dataset. There is no fine-tuning path.
* It does not build your AnnData for you: normalisation, doublet removal and cell-type
  annotation are yours to do first.
* It predicts a cell population at a time, not a labelled trajectory: nothing here assigns
  generated cells to clusters or lineages.

---

## Reproducing the paper's own days instead

That is a different path and is documented in the README under "Generate a withheld day". Two
further requirements that are easy to miss:

* `interp_train_r1.py` and `interp_score2.py` check the md5 of
  `$CELLLAPSE_WORK/code/stack_pipeline.py` against `PIPE_MD5` before they run.
  `fetch_weights.py` places that copy for you.
* Both set `ziln_dir` to `$CELLLAPSE_DATA/differentiation/scripts`, so
  `celllapse/ziln_calib_model.py` has to be copied there.
