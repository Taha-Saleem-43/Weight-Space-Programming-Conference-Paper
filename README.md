# When the Smallest Weight Edit Depends on the Units

**A paired audit of one-weight classifier repairs** (anonymous authors)

A classifier can have dozens of one-weight edits that fix the same error by the same margin. Picking the smallest one seems safe, but in a ReLU network "smallest" depends on the units used for each hidden activation. This study measures how often that changes the chosen edit, and whether other selection rules better preserve correct predictions.

## Key findings

- Rescaling hidden units changed the minimum-magnitude choice in **738 of 900** repair requests, although every candidate behaved identically before and after.
- A path-based score is scale-invariant, but had mixed results on preserving correct predictions.
- Ranking edits by RMS logit change on **64 unlabeled probes** lowered collateral error relative to raw magnitude in all 20 seeds on both datasets.
- **The trade-off:** the same rule fixed fewer additional errors of the target class.
- With only 1 or 4 probes, RMS ranking preserved predictions *worse* than raw magnitude.

## Method

The network is `f_k(x) = Σ_j v_jk · max(0, w_j·x)`.

For a misclassified anchor `a` with true class `t`, each eligible hidden unit `j` gives one candidate repair:

```
g    = max_k f_k(a) − f_t(a) + m        (m = 0.05)
δ_j  = g / h_j(a)                       added to v_jt only
d_j(x) = g · h_j(x) / h_j(a)            effect on the target score for input x
```

To test scale dependence, each unit is rescaled by `c_j > 0` (`w_j → c_j·w_j`, `v_j: → v_j:/c_j`), and each candidate is transported as `δ_j / c_j`. The network's function and each edit's effect are unchanged.

### Selection rules

| Rule | Chooses the candidate with | Scale-invariant |
|---|---|---|
| Raw magnitude | smallest `\|δ_j\|` | No |
| Path-based | smallest `\|δ_j\| · ‖w_j‖₂` | Yes |
| Probe RMS | smallest RMS of `d_j` over the probes | Yes |
| Probe disagreement | fewest changed probe predictions (RMS breaks ties) | Yes |
| Uniform expectation | reference: average outcome over all candidates | Yes |

"Rescaled raw" applies the raw rule after one log-uniform draw of `c_j ∈ [0.1, 10]` per unit and model.

## Experimental setup

| | Optdigits | Pendigits |
|---|---|---|
| Input features | 64 block features | 16 pen-trace coordinates |
| Feature divisor | 16 | 100 |
| Train / test examples | 3,823 / 1,797 | 7,494 / 3,498 |
| Mean unedited test accuracy | 92.63% | 92.25% |
| Eligible requests | 491 | 409 |

- **Seeds:** 0–19. Each shuffles the training split, holds out 512 examples for repair requests and 64 as probes, and fits on the rest.
- **Model:** 96 random hidden units with weights drawn from N(0, 1/d), no biases, and a ridge readout with penalty 0.1.
- **Eligibility:** a misclassified anchor needs at least two hidden activations above 0.01.
- **Ties:** exact RMS ties go to the first eligible index.

## Metrics

- **Collateral error:** percentage of originally correct test examples outside the target class that the edit breaks. Lower is better.
- **Fixed:** previously misclassified test examples of the target class that become correct, beyond the anchor. Higher is better. Compare only within a dataset.

Results are averaged over requests within a seed, then equally over seeds.

## Results

| Selection rule | Optdigits error (%) | Optdigits fixed | Pendigits error (%) | Pendigits fixed |
|---|---|---|---|---|
| Uniform expectation | 9.86 | 8.21 | 9.71 | 23.92 |
| Raw magnitude | 2.31 | 8.81 | 3.40 | 25.51 |
| Rescaled raw | 3.43 | 9.11 | 3.92 | 25.29 |
| Path-based | 2.39 | 8.97 | 3.10 | 25.64 |
| Probe RMS (64) | **0.52** | 2.76 | **0.62** | 11.62 |
| Probe disagreement (64) | 0.56 | 2.79 | 0.73 | 11.24 |

### Probe budget (RMS rule)

| Probes | Optdigits error (%) | Optdigits fixed | Pendigits error (%) | Pendigits fixed |
|---|---|---|---|---|
| 1 | 8.20 | 5.52 | 8.97 | 19.73 |
| 4 | 4.69 | 3.64 | 4.82 | 13.46 |
| 16 | 1.05 | 2.72 | 0.98 | 11.20 |
| 32 | 0.69 | 2.76 | 0.75 | 11.38 |
| 64 | 0.52 | 2.76 | 0.62 | 11.62 |

Sixteen was the first tested budget to beat raw magnitude. This is not a minimum sample size or a guarantee for other tasks.

### Learned features

After training both layers (15 epochs, batch size 128, learning rate 0.1) and refitting the ridge readout:

| | Optdigits | Pendigits |
|---|---|---|
| Choice changed by rescaling | 345 / 436 | 329 / 414 |
| Collateral error, raw → RMS-64 | 1.68% → 0.70% | 2.05% → 0.90% |
| Fixed, raw → RMS-64 | 7.32 → 3.53 | 29.23 → 19.26 |

## Compute cost

No GPU or external inference service is required. On an Intel Core i7-7500U (NumPy 2.3.5, single-threaded OpenBLAS):

- The main random-feature evaluation took 15.28 s, with a peak working set of 59.14 MiB.
- An independent rerun took 11.78 s and reproduced both result files byte for byte.
- The learned-feature evaluation took 17.34 s.

Timings exclude dataset downloads and manuscript compilation.

## Limitations

- Both datasets are digit recognition, with one shallow architecture.
- Only one-weight output-layer edits that raise a single class score are studied.
- Candidates are generated analytically, so the results do not show how often a language-model editor would produce similar menus.
- The test sets are reused across seeds and analyses, and no population significance is claimed.
- The study is exploratory: the Optdigits results informed the Pendigits replication.

## Data

- E. Alpaydin and C. Kaynak, *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository. [doi:10.24432/C50P49](https://doi.org/10.24432/C50P49)
- E. Alpaydin and F. Alimoglu, *Pen-Based Recognition of Handwritten Digits*, UCI Machine Learning Repository. [doi:10.24432/C5MG6K](https://doi.org/10.24432/C5MG6K)


