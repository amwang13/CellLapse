# How CellLapse works

The principle, the three components and every equation the code implements, with the file and
the symbol each one lives in. Written from the released code, not from the paper, so what is
here is what runs. The paper's Methods section states the same model in its own notation.

---

## 1. The idea

A time course gives you cell populations at a few times. Between two of them you know only
the two endpoints, and the usual way to guess what sat in between is a straight line: take the
cells of the earlier day and the cells of the later day and mix them in proportion to time.
That is wrong whenever the path bends. In the blood vessel course the measured midpoint sits
**113% of the endpoint-to-endpoint distance away from the straight interpolant, and nearly
orthogonal to it** — the population leaves the segment entirely and comes back.

So CellLapse does not interpolate. It learns a **flow**: a velocity field in a small latent
space that carries the cloud of cells measured on one day onto the cloud measured on the next
day. Asking for an unsampled time means integrating that flow partway and decoding where the
cells landed.

Three properties follow from how it is built, and they are the reason the output is usable:

- **The output looks like a sequenced sample.** The decoder is a zero-inflated distribution on the count scale per
  gene, not a dense expression value, so a generated day behaves like a real one in the analyses
  you would run on it, and goes into the same tools without a conversion step.
- **No cell-type labels anywhere.** Nothing in the loss knows about clusters, so the
  composition of a generated day is a consequence of the flow, not an input.
- **Each generated cell comes from one measured cell.** Generation starts from a real cell of
  a sampled day and moves it, so you can ask what a population became.

---

## 2. Notation

A cell measured at time $t$ has raw counts $x \in \mathbb{N}^G$ over $G$ genes. The frozen
encoder maps it to $e \in \mathbb{R}^{1600}$. The trainable parts work on a latent state
$z \in \mathbb{R}^{60}$. Time is rescaled to $t \in [0, 1]$ by dividing by the last day of the
course, so uneven spacing is handled: D0 / D3 / D14 / D21 becomes 0 / 0.143 / 0.667 / 1.

`Z_DIM = 60` is the dimension of the semantic latent space of Squidiff, the published generator
compared against, adopted so the two run at the same latent dimension. It is fixed for every
time course and was not tuned.

---

## 3. The three components

### 3.1 Adapter — `Adapter`, `celllapse/stack_pipeline.py`

$$z \;=\; W_3\,\big(\phi\circ\mathrm{Drop}_{0.1}\big)\big(W_2\,(\phi\circ\mathrm{Drop}_{0.1})(W_1\,\mathrm{LN}(e))\big)$$

LN is layer normalization over the 1,600 input dimensions, $\phi$ is SiLU, dropout rate 0.1,
and $W_1, W_2, W_3$ are affine maps with output widths **512, 512, 60**.

### 3.2 Temporal model — `BellSDE`, `celllapse/stack_pipeline.py`

An Itô stochastic differential equation with diagonal noise:

$$dz_t \;=\; f_\theta(z_t, t)\,dt \;+\; g_\theta(z_t, t)\,dW_t$$

Time enters both networks through a sinusoidal embedding $\tau(t) \in \mathbb{R}^{64}$ with
$\tau_k = \sin(t\,\omega_k)$ and $\tau_{k+32} = \cos(t\,\omega_k)$,
$\omega_k = 10000^{-k/32}$.

**Drift** $f_\theta$ is an MLP on $[z, \tau(t)]$ with widths 124 → 256 → 256 → 60, SiLU.

**Diffusion** $g_\theta$ is deliberately shaped so that noise vanishes at both measured days
and is largest in between — the endpoints stay pinned to the measured distributions while the
path between them is free to bow away from a straight line:

$$g_\theta(z,t) \;=\; \Big[\sigma_{\min} + (\sigma_{\max}-\sigma_{\min})\,\mathrm{sigmoid}\big(h_\theta(z,\tau(t))\big)\Big]\cdot \exp\!\left(-\tfrac{1}{2}\Big(\tfrac{t-c}{\Delta}\Big)^{2}\right)$$

where $h_\theta$ is an MLP with widths 124 → 64 → 64 → 60, $c$ and $\Delta$ are the midpoint
and the length of the interval spanned by the sampled days, $\sigma_{\min} = 10^{-3}$,
$\sigma_{\max} = 2$, and the exponent's argument is clipped to $[-3, 3]$.

Integration is **Euler–Maruyama in 80 uniform steps** (`integrate`, via `torchsde`).

> **Be honest about the noise.** In the trained models the diffusion settles near its lower
> bound: mean 0.0009 to 0.0039 across the 18 blood vessel and 24 inner ear models, and the
> displacement it adds is 0.5% of the displacement from the drift (median; maximum 2.9%). The
> learned dynamics are effectively deterministic. Variation among generated cells comes from
> the different starting cells and from count sampling in the decoder, not from the SDE noise.
> Setting the diffusion to zero changes the Wasserstein-1 distance from 11.94 to 11.93
> (blood vessel) and from 11.14 to 11.13 (inner ear).

### 3.3 Count decoder — `ZILNCalibHead`, `celllapse/ziln_calib_model.py`

A shared trunk of three width-512 SiLU layers feeds three linear heads, giving per gene $g$ a
location $\mu_g$, a log scale $\log\sigma_g$ and a zero logit:

$$P(x_g = 0) = \pi_g, \qquad P(x_g = v \mid v > 0) = (1-\pi_g)\cdot \mathrm{LogNormal}(v;\,\mu_g,\,\sigma_g^2)$$

with $\pi_g = \mathrm{sigmoid}(\text{logit}_g)$.

This zero component is the single most load-bearing part of the model. Removing it moves the
Wasserstein-1 distance from 11.94 to **19.32** in blood vessel organoids and from 11.14 to
**22.03** in inner ear organoids — far more than any other ablation.

---

## 4. Training

Two stages. The encoder is frozen throughout.

### Stage 1 — adapter and decoder together (`stage_train`)

$$\mathcal{L}_1 \;=\; \mathrm{NLL}_{\text{ZILN}}(x,\,\mu,\,\sigma,\,\pi) \;+\; \frac{0.1}{|D_B|}\sum_{d \in D_B} \overline{\mathrm{Var}}\big(\{z_i : d_i = d\}\big)$$

The first term is the negative log-likelihood above, averaged over cells and genes
(`ziln_nll`). The second keeps cells of the same sampled day compact in the latent space:
$D_B$ is the set of days present in the batch, and the inner quantity is the per-dimension
variance of that day's latent states, averaged over the 60 dimensions.

AdamW, learning rate $10^{-3}$, batches of 256 cells, gradient-norm clipping at 5.

### Stage 2 — the SDE, with the adapter and decoder frozen (`stage_sde`)

$$\mathcal{L}_2 \;=\; \mathrm{S}_\varepsilon\Big(\Phi_{t_i \to t_j}(Z_i),\; Z_j\Big)$$

$\Phi$ is the flow of the latent equation integrated from day $i$ to day $j$, $Z_i$ and $Z_j$
are batches of **128** latent states drawn from the two days, and $\mathrm{S}_\varepsilon$ is
the **Sinkhorn divergence with quadratic cost and blur 0.1** (`geomloss.SamplesLoss(loss=
"sinkhorn", p=2, blur=0.1)`). At each step the pair $(i, j)$ is drawn uniformly from the
**adjacent** sampled days.

AdamW, learning rate $10^{-3}$, gradient-norm clipping at 10, a checkpoint every 2,000 steps.

This is why no cell-type label is needed: the loss compares **two clouds of cells**, not two
labelled cells. Nothing tells the model which cell should become which.

### Step counts

The paper used 40,000 steps for each stage. In the leave-one-day-out folds of the two organoid
courses the checkpoint was selected on a **second** withheld day, never on the day being
reconstructed; in every other design the checkpoint at step 40,000 was used, the step selected
most often. The pipeline for your own data (`celllapse/stack_pipeline.py`) uses the same budget
and the checkpoint at step 40,000, and never selects on a held-out time point.

---

## 5. Generating a day

1. Take the measured cells of the nearest preceding sampled day (the paper uses 6,000) and
   encode them with the frozen encoder.
2. Push them through the adapter to get $z$.
3. Integrate the SDE from that day's time to the requested time.
4. Decode once per cell (`ziln_sample`):

$$\hat{x}_g \;=\; \big(1 - \mathrm{Bernoulli}(\pi_g)\big)\cdot \min\big(\exp(\mu_g + \sigma_g \epsilon),\; 200\big), \qquad \epsilon \sim \mathcal{N}(0,1)$$

Cell number is conserved by construction — one generated cell per starting cell — so
proliferation and death are not represented.

`ziln_mean` returns the analytic mean $(1-\pi_g)\exp(\mu_g + \sigma_g^2/2)$ instead. It is
smoother, and it is **not** what the paper reports: an average has no zeros and cannot be
clustered. Use `ziln_sample` unless you specifically want the expectation.

### Numerical clamps

They are load-bearing, and training and sampling use different ones:

| Where | Quantity | Range |
| --- | --- | --- |
| Training (`ziln_nll`) | $\pi$ | $[0.01,\,0.99]$ |
| Training | $\log\sigma$ | $[-2,\,2]$ |
| Training | $\mu$ | $[-8,\,8]$ |
| Training | standardized residual $z$ | $[-10,\,10]$ |
| Training | value counted as zero | $< 0.01$ |
| Sampling (`ziln_sample`) | $\log\sigma$ | $[-3,\,3]$ |
| Sampling | decoded count | $[0,\,200]$ |

The sampling clamp of 200 belongs to a **raw-count** decoder. A decoder trained on
log-normalised expression would need a much smaller one; `DECODE_CLAMP` is where it lives.

---

## 6. What each component is worth

One component removed at a time, everything else kept including the random seeds. Scored by
Wasserstein-1 to the measured cells of the withheld day in 50 principal components fitted on
the training days, averaged over three seeds. Lower is better.

| Model | Blood vessel | Inner ear |
| --- | --- | --- |
| Full model | **11.94** | **11.14** |
| Diffusion term set to zero | 11.93 | 11.13 |
| Decoder returns its mean instead of a sample | 13.66 | 14.17 |
| Source day decoded without the temporal model | 14.29 | 13.60 |
| Zero component removed | 19.32 | 22.03 |

Read it as: the zero component matters most, the temporal model and count sampling matter
about equally, and the SDE's noise term does not matter at all. The adapter and the
compactness term cannot be removed without retraining and were not ablated.

The reference used throughout the paper for "no temporal model" is the **flanking-day
mixture**: draw cell representations from the two flanking sampled days with probability
linear in time, $w = (t - t_{lo}) / (t_{hi} - t_{lo})$ for the later day, using the same frozen
encoder, adapter and decoder. It is an internal reference, not a published method.

---

## 7. Limits that follow from the construction

- **No extrapolation.** The SDE is defined only between the first and last sampled day.
- **No transfer.** The decoder has one output per gene of its own fold's gene set and the SDE
  is fitted to one course. A trained model does not move to another dataset; only the frozen
  encoder carries across.
- **Not a perturbation model.** Nothing in the objective represents an intervention.
- **Cell number is conserved**, so proliferation and death are not represented.
- **At least two sampled time points** are required; the code refuses fewer.

---

## 8. Where to look in the code

| Thing | File, symbol |
| --- | --- |
| Adapter | `celllapse/paper/stack_pipeline.py`, `Adapter` |
| Time embedding | `celllapse/paper/stack_pipeline.py`, `sinusoidal_t_embed` |
| SDE, drift and diffusion | `celllapse/paper/stack_pipeline.py`, `BellSDE.f`, `BellSDE.g` |
| Integration | `celllapse/paper/stack_pipeline.py`, `integrate` |
| Decoder | `celllapse/ziln_calib_model.py`, `ZILNCalibHead` |
| Likelihood | `celllapse/ziln_calib_model.py`, `ziln_nll` |
| Sampling, analytic mean | `celllapse/paper/stack_pipeline.py`, `ziln_sample`, `ziln_mean` |
| Stage 1 | `celllapse/paper/stack_pipeline.py`, `stage_train` |
| Stage 2 | `celllapse/stack_pipeline.py`, `stage_sde` (the engine's loop restricted to adjacent days, as `celllapse/paper/interp_train_r1.py` does) |
| Checkpoint | `celllapse/stack_pipeline.py`, `_final_ckpt` (last step) |
| Held-out check | `celllapse/stack_pipeline.py`, `stage_validate`; the distance in `celllapse/heldout_scoring.py`; the optional Waddington-OT row in `celllapse/wot_reference.py` |
| Generation | `celllapse/generate_cells.py`; start-day rule in `celllapse/stack_pipeline.py`, `_start_anchor` |
| Encoding | `celllapse/stack_pipeline.py`, `_encode_modeC` |
