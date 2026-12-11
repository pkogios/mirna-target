# Experiment log

All numbers are **validation** results (no test data has been downloaded).
ROC-AUC with 95% bootstrap interval from `mirna_eval`, model seed 0, one run each
unless stated. Reproduce any row with `python -m mirtar.train --model <name> [--split group]`
followed by `bash scripts/evaluate_all.sh <split>`.

Data: 8,140 training pairs (4,084 positive), 435 distinct miRNAs, 3,933 distinct
targets. `stratified` split: 6,512 / 1,628. `group` split: 6,561 / 1,579, no
miRNA seed family shared between the two sides.

**Note (2026-12-11).** E2-E6 were run with early stopping on the validation set.
That was replaced by an inner stopping set (decisions D10), and every model that
stops early was run again: the current numbers are in **E7** and **E8**, and the
files under `results/` are the new ones. The E2-E6 numbers of M1, M2, M3, the
example CNN and the ensembles are kept below as a record only. The M2 ablations
(`m2_bias_only`, `m2_scalar_bias`) and the three-model ensembles were not run
again and their result files were removed (about 25 min per M2 run on a CPU).

## E1. Is there a shortcut in the synthetic negatives? (not in either sequence alone; see E8)

| Model | sees | stratified | group |
|---|---|---|---|
| `mirna_only` | miRNA k-mers | 0.438 | 0.500 |
| `target_only` | target k-mers | 0.476 | 0.351 |
| `kmer_logistic` | both, no interaction | 0.451 | – |

No single sequence predicts the label. `target_only` is *below* chance because
of how negatives were built: 82% (stratified) / 86% (group) of validation
negatives use a target that is a positive in training, paired with another
miRNA. A model that memorises "this target binds" is therefore wrong on purpose.
Consequence: a model can only succeed by looking at the pair.

Correction (2026-12-11): this does not mean the labels carry no shortcut at all.
Whether a validation site was seen in fitting is itself informative (seen sites
are mostly negatives, new sites mostly positives): the yes/no "new site" alone
gives a validation ROC-AUC well above 0.5 (E8). A model that learned "seen site
-> negative" would profit from it on our random validation split and lose on the
official test set (new chromosome-1 sites). E8 checks whether our models do.

## E2. Reference points

| Model | stratified | group |
|---|---|---|
| `seed_rule` (best seed complementarity, nothing learned) | 0.738 [0.715, 0.761] | 0.759 |
| `example_cnn` (course example network, our re-implementation) | 0.805 [0.783, 0.825] | 0.806 [0.784, 0.827] |

Only 22% of training positives contain a canonical 6-mer seed match (1.4% of
negatives), which is why the seed rule is precise but misses most positives.

## E3. M1: features + gradient boosting

| Variant | stratified | group |
|---|---|---|
| `m1_features_gbm` (all 72 features) | 0.867 [0.849, 0.884] | 0.850 |
| `m1_no_seed` (without seed_ and site_ features) | 0.869 | 0.847 |
| `m1_composition_only` | 0.720 | not run |

- M1 beats the example CNN by 0.064 ROC-AUC [0.046, 0.082], paired bootstrap p = 0.002
  (computed for `m1_no_seed`; the two M1 variants do not differ, p = 0.38).
- Removing the explicit seed features changes nothing. The `glob_` features
  (longest Watson–Crick stretch anywhere, best diagonal) carry the signal and
  cover seed matches as a special case. SHAP per group: glob 1.82, comp 0.89,
  seed 0.42, ext 0.23, site 0.19; top feature `glob_longest_wc_run`.
- Composition alone reaches 0.72. Trees can combine miRNA and target composition
  (a G-rich miRNA with a C-rich target), so this is a weak interaction signal,
  not a single-sequence shortcut (see E1).
- By site type (stratified): pairs with no canonical site are 85% of validation
  and are the hard part (ROC-AUC 0.828).

## E4. M3: complementarity CNN

| Variant | stratified | group |
|---|---|---|
| `m3_complementarity_cnn` | 0.871 [0.854, 0.887] | 0.834 [0.814, 0.854] |

Early stopping selected epoch 8 of 16 (validation loss 0.445; it overfits
quickly afterwards: training loss 0.33, validation 0.51 at epoch 16).
5-fold out-of-fold ROC-AUC on the training part: 0.848–0.864.
Input-gradient saliency follows diagonals of the pair grid, and averaged over
validation positives it peaks at miRNA positions 4–7 (1.47–1.60 times uniform;
seed positions 2–8 average 1.40), although the network was never told where the
seed is. On the group split early stopping selected epoch 4, and M3 loses more
than M1 on unseen miRNA families (0.834 vs 0.850).

## E5. M2: cross-attention (weaker than expected)

| Variant | pairing information | stratified |
|---|---|---|
| `m2_scalar_bias` | learned bias per pair type on attention logits | 0.766 [0.745, 0.786] |
| `m2_bias_only` | bias from a 3×3 convolution over the pair grid | 0.752 |
| `m2_cross_attention` | convolutional bias + pairing added to attended values | 0.772 [0.748, 0.795] |

All variants *underfit* (training loss still about 0.53 after 27 epochs, where
M3 reaches 0.45 in 8), so the problem is optimisation of this architecture on
6,512 examples, not overfitting. Changing how pairing information enters the
attention did not help. We stopped after two redesigns; see the open question in
`decisions.md`.

The three variants are within each other's intervals. `m2_cross_attention` is
kept as M2 because it is nominally the best; 5-fold out-of-fold ROC-AUC
0.741–0.770. Not run on the group split. Its target→miRNA attention is highest on
miRNA positions 2–8 (1.28 times uniform, peak 2.18 at position 3) with a second
rise at positions 13–16, the 3′ supplementary region.

## E6. Ensembles

| Combination | stratified |
|---|---|
| mean of M1 and M3 | 0.880 [0.863, 0.896] |
| stack of M1 and M3 (weights 0.69 / 0.33) | 0.879 [0.863, 0.895] |

The mean of M1 and M3 beats M3 by 0.0095 [0.004, 0.015] (p = 0.002) and M1 by
0.013 [0.007, 0.019] (p = 0.002). Stacking is not better than the plain mean
(p = 0.21).

All ensembles, both splits:

| Combination | stratified | group |
|---|---|---|
| stack of M1, M2, M3 (weights 0.63 / 0.23 / 0.29) | 0.881 [0.865, 0.897] | – |
| mean of M1 and M3 | 0.880 [0.863, 0.896] | 0.855 [0.837, 0.874] |
| mean of M1, M2, M3 | 0.879 [0.863, 0.895] | – |
| stack of M1 and M3 | 0.879 [0.863, 0.895] | 0.855 [0.838, 0.874] |

- Adding M2 does not help: the three-model stack is not better than the mean of
  M1 and M3 (difference 0.001, p = 0.57).
- The three-model stack beats M1 by 0.014 [0.009, 0.019] (p = 0.002) and M3 by
  0.010 [0.003, 0.018] (p = 0.008).
- Group split: the M1+M3 stack beats M1 by 0.005 [0.001, 0.010] (p = 0.022) and
  M3 by 0.022 [0.012, 0.032] (p = 0.002).
- Candidate final model: the plain mean of M1 and M3. It is as good as anything
  else, has no fitted weights, and holds on both splits.

## E7. All early-stopping models again, stopping on an inner set (D10, 2026-12-11)
Same settings and seed as before; only the stopping set changed: 10% of the
training part, whole similar-site groups (`stratified`) or seed families
(`group`), never the validation set. `scripts/rerun_d10_d11.sh`, logs in `logs/`
(not committed). CPU only, the library versions of this run reproduce the old
M1 exactly with the old protocol (0.8673, 353 rounds), so the changes below come
from the protocol. Validation ROC-AUC [95% CI] (`results/<split>/comparison/comparison.csv`):

| Model | stratified, before | stratified, now | group, before | group, now | epochs/trees now (strat.) |
|---|---|---|---|---|---|
| M1 `m1_features_gbm` | 0.867 | 0.868 [0.849, 0.883] | 0.850 | 0.847 [0.829, 0.867] | 320 |
| M3 `m3_complementarity_cnn` | 0.871 | 0.860 [0.842, 0.877] | 0.834 | 0.837 [0.817, 0.858] | 4 (was 8) |
| M2 `m2_cross_attention` | 0.772 | 0.755 [0.733, 0.778] | – | – | 10 (was 17) |
| example CNN | 0.805 | 0.801 [0.778, 0.823] | 0.805 | 0.754 [0.730, 0.777] | 10 |
| mean of M1 and M3 | 0.880 | **0.873** [0.856, 0.889] | 0.855 | **0.853** [0.835, 0.872] | – |
| stack of M1 and M3 | 0.879 | 0.874 [0.856, 0.889] | 0.855 | 0.853 [0.835, 0.873] | – |

- M1 does not change: its stopping point barely matters for gradient boosting.
- The neural models lose 0.01-0.02 on `stratified`: part of their old score came
  from stopping at the best epoch for the validation set itself. They now stop
  earlier (M3 after 4 epochs), because the stopping set holds unseen sites.
- The order of M1 and M3 on `stratified` is reversed (M3 was 0.003 above M1,
  now 0.008 below); the rest of the order is unchanged: mean of M1 and M3 > M1 >
  M3 > example CNN > M2. The example CNN loses 0.004 on `stratified` but 0.052
  on `group`.
- The new protocol changes two things at once (10% fewer fitting rows, and a
  stopping set of unseen sites instead of the validation set), so this table
  does not separate the two causes of the drop or of the earlier stopping.

## E8. Do the models gain from recognising target sites? (no sign of it; D11, 2026-12-11)
`python -m mirtar.site_check --models m1_features_gbm m3_complementarity_cnn m2_cross_attention example_cnn ensemble_mean_m1m3 --combine m1_features_gbm m3_complementarity_cnn`
-> `results/stratified/site_check/`. Every out-of-fold model stops early on its
own stopping set inside its own fitting rows (D8, `scripts/rerun_oof_folds.sh`);
the fold of each row is stored next to its prediction, and both models were
checked to use the same folds. This version replaces a first one in which the
fold models reused the rounds of the main run (Codex review, 2026-12-11); the
conclusions did not change, the numbers moved by at most 0.005.

Out-of-fold ROC-AUC inside the training part, 5 folds, mean (sd)
(`cv_schemes.csv`, `combination_cv_folds.csv`):

| Model | usual folds | site-grouped folds | drop |
|---|---|---|---|
| M1 | 0.857 (0.014) | 0.858 (0.011) | -0.002 |
| M3 | 0.859 (0.006) | 0.855 (0.008) | 0.003 |
| mean of M1 and M3 | 0.869 (0.008) | 0.868 (0.009) | 0.001 |

- Rule of D11 (a drop of more than 0.02 = gains from site memorisation): no
  model crosses it. This is a practical rule, not a test: the site-grouped folds
  also differ from the usual ones in which pairs they hold out, and five folds
  give a rough estimate. What it shows is that M1 and M3 score the same when no
  similar site of the held-out rows was seen in fitting. M2 and the example CNN
  have no out-of-fold predictions; for them only the validation slices below exist.
- **Main model, re-checked inside the training part:** the plain mean of M1 and
  M3 beats each of the two models in every one of the 5 folds, in both schemes
  (by 0.004-0.021 ROC-AUC per fold; 0.869 against 0.857 / 0.859 with usual folds,
  0.868 against 0.858 / 0.855 site-grouped). The mean has no fitted weights.
  This confirms, without validation labels, the choice first made on validation
  in E6; the same out-of-fold numbers serve for the choice and for this report,
  so they are not an independent estimate of the final score.

Validation rows split by whether their site occurs among the 5,860 rows the
models were fitted on (similar sites; the stopping set does not count as seen;
`validation_slices.csv`, report only):

| Model | all (1628) | site seen (1122, 41% positive) | new site (506, 71% positive) |
|---|---|---|---|
| mean of M1 and M3 | 0.873 | 0.867 | 0.887 |
| M1 | 0.868 | 0.865 | 0.873 |
| M3 | 0.860 | 0.850 | 0.884 |
| example CNN | 0.801 | 0.797 | 0.822 |
| M2 | 0.755 | 0.751 | 0.773 |
| yes/no "new site" alone | 0.632 | – | – |

- Whether a site was seen in fitting carries label information on its own
  (ROC-AUC 0.632; 0.647 with identical sites only), because the negatives reuse
  sites that are positives for other miRNAs (E1). A model that exploited it
  would score higher on seen sites. Ours do not: every model scores the same or
  higher on new sites. With `exact` instead of `similar` sites the numbers move
  by less than 0.01 (same file).
- The slices differ in their share of positives and in which miRNAs and sites
  they contain, and the new-site slice is small, so the differences between the
  slices are uncertain; they are a report, not a test.

Validation ROC-AUC with 95% bootstrap intervals over rows and over groups of
similar validation sites (`validation_site_bootstrap.csv`, 2,000 draws): mean
of M1 and M3 0.873, rows [0.856, 0.890], site groups [0.855, 0.890]. The two
kinds of interval are nearly the same for every model, because the 1,628
validation rows fall into 1,387 site groups, so few validation rows share a
site. Rows that share a miRNA (98.6%) are not resampled together: those
intervals are still somewhat too narrow.

Saved models (`artifacts/<split>/<model>_seed0.pkl`, not in git) reproduce the
saved validation predictions of M1, M3 and their mean exactly (largest
difference 0.0), and the chain predict -> mean -> `mirna_eval evaluate
--threshold 0.5` runs (ROC-AUC 0.8732).

## Not done yet
- M2 on the `group` split, M2 out-of-fold predictions, and several seeds per model.
- A bootstrap that resamples miRNAs and sites together (two-way clustering).
- Hyperparameter tuning (all settings are first guesses).
- The final test evaluation.
