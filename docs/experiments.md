# Experiment log

All numbers are **validation** results (no test data has been downloaded).
ROC-AUC with a 95% bootstrap interval from `mirna_eval` that resamples whole
miRNAs (`comparison.csv`; rows of one miRNA are not independent), model seed 0,
one run each unless stated. Reproduce a row with
`python -m mirtar.train --model <name> [--split group]` followed by
`bash scripts/evaluate_all.sh <split>`; `scripts/rerun_*.sh` repeat whole batches.

Data: 8,140 training pairs (4,084 positive), 435 distinct miRNAs, 3,933 distinct
targets. `stratified` split: 6,512 / 1,628. `group` split: 6,561 / 1,579, no
miRNA seed family shared between the two sides.

**History (read this first).** The log was rewritten on 2026-12-11, twice.
(1) Early stopping used to look at the validation set; it now uses an inner
stopping set (D10, E7). (2) A review found that M1 never searched the last of
the 44 possible seed registers of the target (the 7-nt seed match fits in 44
positions, the code used 43) and, in a second round, that 6-nt matches were
also missed at the ends of the target (D12, E7). Everything that depends on M1 or on the
stopping rule was run again; the numbers below are the current ones, the files
under `results/` are the current files. The older numbers of E3-E6 are not kept
(they describe models that no longer exist); `git log` has them. The M2
ablations (`m2_bias_only`, `m2_scalar_bias`) and the three-model ensembles were
not run again (about 25 min per M2 run on a CPU), and their result files were
removed.

## E1. Is there a shortcut in the synthetic negatives? (not in either sequence alone; see E8)

| Model | sees | stratified | group |
|---|---|---|---|
| `mirna_only` | miRNA k-mers | 0.438 | 0.500 |
| `target_only` | target k-mers | 0.476 | 0.351 |
| `kmer_logistic` | both, no interaction | 0.451 | – |

None of these single-sequence models predicts the label well; on the `group`
split `target_only` ranks the pairs backwards (0.351, i.e. 0.649 if its scores are
inverted). That is a diagnostic, not a usable predictor, and it comes from how
negatives were built: 82% (stratified) / 86% (group) of validation negatives use
a target that is a positive in training, paired with another miRNA. A model that
memorises "this target binds" is therefore wrong on purpose.

This does not mean the labels carry no shortcut at all. Whether a validation
site was seen in fitting is itself informative (seen sites are mostly
negatives, new sites mostly positives): the yes/no "new site" alone gives a
validation ROC-AUC of 0.632 (E8). A model that learned "seen site -> negative"
would profit from it on our random validation split and lose on the official
test set (new chromosome-1 sites). E8 checks whether our models do.

## E2. Reference points

| Model | stratified | group |
|---|---|---|
| `seed_rule` (best seed complementarity, nothing learned) | 0.738 [0.710, 0.766] | 0.759 [0.700, 0.804] |
| `example_cnn` (course example network, our re-implementation) | 0.801 [0.779, 0.824] | 0.754 [0.709, 0.785] |

Only 22% of training positives contain a canonical 6-mer seed match (1.4% of
negatives; measured on the training part with the current code: 22.3% and 1.4%), which is why the seed rule is precise but misses most positives.

## E3. M1: features + gradient boosting

| Variant | stratified | group |
|---|---|---|
| `m1_features_gbm` (all features) | 0.867 [0.848, 0.884] | 0.848 [0.804, 0.883] |
| `m1_without_seed_and_site` (drops the `seed_` and `site_` groups) | 0.866 [0.846, 0.882] | 0.846 [0.803, 0.880] |
| `m1_composition_only` | 0.711 [0.681, 0.737] | 0.700 [0.655, 0.733] |

- Dropping the seed and site features changes nothing (0.867 against 0.866). The ablation also differs in a setting: the full M1 has `reg_lambda: 1.0`, the ablations the LightGBM default.
  This is **not** a seed-free model: the `ext_` features (pairing beyond the seed,
  measured along the best seed register) and the `glob_` features that mention
  the seed register stay in. What the ablation shows is that the `glob_`
  features (longest Watson-Crick stretch anywhere, best diagonal) together with
  `ext_` and composition are enough to reach the same score. It does not isolate the
  `glob_` features and does not show that seed matches are unimportant.
  SHAP per feature group of the final M1 (`results/stratified/interpretation/`,
  descriptive only): glob 1.70, comp 0.58, seed 0.34, ext 0.16, site 0.12; top
  feature `glob_longest_wc_run`.
- The `glob_best_diagonal_wc` feature looks only at placements where the miRNA and the target overlap by at
  least 8 nt (a shorter overlap at the end of the target cannot hold a seed); it is not "the best pairing anywhere".
- Composition alone reaches 0.71 (stratified) and 0.70 (group). Out-of-fold
  predictions inside the training part (5 folds) give 0.718 with the usual
  folds, 0.737 with site-grouped folds and 0.679 with miRNA-family-grouped
  folds. It does not lose anything when similar sites are held out, so it does
  not depend on recognising sites. It does lose when whole miRNA families are held
  out; this fits composition carrying some information about which miRNA it is,
  but those folds also differ in other ways, so this is a hint, not a proof.
- By site type (stratified, M1): pairs with no canonical site are 84% of
  validation and are the hard part (ROC-AUC 0.828). The 8mer row has only
  positives, so its ROC-AUC is undefined (shown as empty).
- Seed variance (E9): five model seeds give 0.8658 (sd 0.0011); seed 0, the one
  used everywhere else, is the best of the five (0.8675).

## E4. M3: complementarity CNN

| Variant | stratified | group |
|---|---|---|
| `m3_complementarity_cnn` | 0.860 [0.837, 0.879] | 0.837 [0.793, 0.876] |

Early stopping on the inner set picked epoch 4 (stratified). 5-fold out-of-fold
ROC-AUC on the training part: 0.855-0.868 (usual folds). On `group` M3 reaches
0.837 and M1 0.848, which is within their intervals.
Input-gradient saliency of the final M3 follows diagonals of the pair grid;
averaged over validation positives it peaks at miRNA positions 6-7 (1.55-1.57
times uniform; seed positions 2-8 average 1.36), although the network was given the position of each miRNA nucleotide
(an input channel) but never told where the seed is. This is a description of one trained network, not a test
of what the model "knows". Regenerate with `python -m mirtar.interpret`.

## E5. M2: cross-attention (weaker than expected)

`m2_cross_attention`: 0.755 [0.725, 0.780] (stratified). It fits poorly (its
training loss stays far above M3's) and generalises poorly to unseen sites: the
loss on the stopping set is lowest at epoch 10 and rises afterwards while the
training loss still falls. We did not find out why (optimisation, capacity and
early overfitting are all possible). Two redesigns of how pairing
information enters the attention (a learned bias per pair type, a convolutional
bias, pairing added to the attended values) did not help; their variants are
within each other's intervals and their result files were removed (see History).
M2 is kept as a documented weaker model. Not run on the `group` split, no
out-of-fold predictions, no saved model (so no attention figure). See the open
question in `decisions.md`.

## E6. Ensembles (both splits, current models)

| Combination | stratified | group |
|---|---|---|
| mean of M1 and M3 (**main model**) | **0.8725** [0.852, 0.890] | **0.8534** [0.810, 0.889] |
| stack of M1 and M3 | 0.8728 [0.852, 0.890] | 0.8535 [0.810, 0.889] |

Paired comparisons of the mean of M1 and M3 with the others, resampling whole
miRNAs (`mirna_eval compare --cluster-by mirna`, 1,000 draws,
`results/<split>/comparison/paired_tests.csv`). They are descriptive: the main
model was named after seeing validation scores (D13), and 44 (stratified) and
36 (group) p-values (each other model, 4 metrics) are printed with no correction.
The smallest possible p-value with 1,000 draws is 0.002, so "p = 0.002" means p <= 0.002.

| mean of M1 and M3 minus | stratified | group |
|---|---|---|
| M1 | +0.005 [-0.001, 0.010], p = 0.09 | +0.005 [-0.003, 0.014], p = 0.18 |
| M3 | +0.013 [0.008, 0.019], p <= 0.002 | +0.016 [0.007, 0.023], p <= 0.002 |
| stack of M1 and M3 | -0.0003 [-0.001, 0.0005], p = 0.42 | -0.0001 [-0.003, 0.003], p = 0.97 |

- Honest reading: on validation the mean is clearly better than M3, but its
  advantage over M1 (about 0.005) cannot be told apart from noise, on either
  split. The case for the mean rests on E8: inside the training part it is
  better than M1 and than M3 in every one of the 5 folds, under both fold schemes.
- The plain mean is not worse than the stack and has no fitted weights.
- The row-level bootstrap used in the first version of this log gave intervals
  that were too narrow; the numbers above replace it.

## E7. Protocol changes of 2026-12-11 and what they did to the numbers

**D10: stopping set instead of validation.** Same settings and seed as before;
only the stopping set changed: 10% of the training part, whole similar-site
groups (`stratified`) or seed families (`group`), never the validation set. The
library versions of this run reproduce the old M1 exactly with the old protocol
(0.8673, 353 rounds), so the changes come from the protocol. Two things changed
at once (10% fewer fitting rows, and a stopping set of unseen sites instead of
the validation set), so this does not separate the two causes.

**D12: seed matches at the ends of the target.** M1 now searches the 44
positions where a 7-nt seed match fits inside the 50-nt target (before: 43),
and the 46 positions where a 6-nt match (positions 2-7 or 3-8) fits. A match
at the very end of the target was missed before. This changes the features of a few
rows only; the validation ROC-AUC of M1 did not move beyond the seed noise
(0.868 after D10, 0.867 now) and neither did that of the main model
(0.873 and 0.873). The `site_type` of a few validation rows changed. M3 and M2
do not use these features and were not run again for D12.

Validation ROC-AUC, stratified: before D10 -> after D10 -> now (after D12).

| Model | before D10 | after D10 | now | group: before D10 -> now |
|---|---|---|---|---|
| M1 `m1_features_gbm` | 0.867 | 0.868 | 0.867 | 0.850 -> 0.848 |
| M3 `m3_complementarity_cnn` | 0.871 | 0.860 | 0.860 | 0.834 -> 0.837 |
| M2 `m2_cross_attention` | 0.772 | 0.755 | 0.755 | – |
| example CNN | 0.805 | 0.801 | 0.801 | 0.805 -> 0.754 |
| mean of M1 and M3 | 0.880 | 0.873 | 0.873 | 0.855 -> 0.853 |

- Early stopping on validation had flattered the neural models by 0.01-0.02:
  part of their old score came from stopping at the best epoch for the validation
  set itself. They now stop earlier (M3 after 4 epochs instead of 8), because the
  stopping set holds unseen sites. The order of M1 and M3 on `stratified` is
  reversed (M3 was 0.003 above M1, now 0.008 below). The example CNN loses 0.004
  on `stratified` and 0.051 on `group`.
- The ablation `m1_no_seed` was renamed `m1_without_seed_and_site` because it
  does not remove the seed information completely (E3).

## E8. Do the models gain from recognising target sites? (no sign of it; D11, 2026-12-11)
`python -m mirtar.site_check --models m1_features_gbm m3_complementarity_cnn m2_cross_attention example_cnn ensemble_mean_m1m3 --combine m1_features_gbm m3_complementarity_cnn`
-> `results/stratified/site_check/`. Every out-of-fold model stops early on its
own stopping set inside its own fitting rows (D8); the fold of each row is stored
next to its prediction and the script refuses to combine models that used
different folds.

Out-of-fold ROC-AUC inside the training part, 5 folds, mean (sd)
(`cv_schemes.csv`, `combination_cv_folds.csv`):

| Model | usual folds | site-grouped folds | drop |
|---|---|---|---|
| M1 | 0.855 (0.014) | 0.857 (0.010) | -0.002 |
| M3 | 0.858 (0.006) | 0.855 (0.008) | 0.003 |
| mean of M1 and M3 | 0.868 (0.009) | 0.868 (0.009) | 0.000 |

- Rule of D11 (a drop of more than 0.02 = gains from site memorisation): no
  model crosses it. This is a practical rule, not a test: five folds with an sd of
  about 0.01 can hardly see a drop smaller than about 0.02, and the site-grouped folds
  also differ from the usual ones in which pairs they hold out. What it shows is
  that M1 and M3 score about the same when no similar site of the held-out rows
  was seen in fitting, so a strong dependence on site memorisation is unlikely.
  M2 and the example CNN have no out-of-fold predictions; for them only the
  validation slices below exist.
- **Main model, re-checked inside the training part:** the plain mean of M1 and
  M3 beats each of the two models in every one of the 5 folds, in both schemes
  (by 0.003-0.021 ROC-AUC per fold). The mean has no fitted weights. The same
  out-of-fold numbers served for the choice and are reported here, so they are
  not an independent estimate of the final score.

Validation rows split by whether their site occurs among the 5,860 rows the
models were fitted on (similar sites; the stopping set does not count as seen;
`validation_slices.csv`, report only):

| Model | all (1628) | site seen (1122, 41% positive) | new site (506, 71% positive) |
|---|---|---|---|
| mean of M1 and M3 | 0.873 | 0.866 | 0.888 |
| M1 | 0.867 | 0.864 | 0.877 |
| M3 | 0.860 | 0.850 | 0.884 |
| example CNN | 0.801 | 0.797 | 0.822 |
| M2 | 0.755 | 0.750 | 0.772 |
| yes/no "new site" alone | 0.632 | – | – |

- Whether a site was seen carries label information on its own (ROC-AUC 0.632;
  0.647 with identical sites only), because the negatives reuse sites that are
  positives for other miRNAs (E1). A model that exploited it would score higher on
  seen sites. Ours score the same or higher on new sites. This points the same way
  as the out-of-fold check, but it does not by itself rule out a shortcut:
  the slices differ in their share of positives and in which miRNAs and sites they
  contain, and the new-site slice is small. They are a report, not a test.
- Validation ROC-AUC with 95% intervals over rows and over groups of similar
  validation sites (`validation_site_bootstrap.csv`, 2,000 draws): mean of M1
  and M3 0.8725, rows [0.855, 0.890], site groups [0.855, 0.890]. They are nearly
  the same for every model, because the 1,628 rows fall into 1,387 site groups. They are
  intervals of single AUCs, not of differences; paired intervals over miRNAs are
  in E6 (93% of validation rows share their miRNA with another validation row, so
  rows are not independent).

Saved models (`artifacts/<split>/<model>_seed0.pkl`, not in git) reproduce the
saved validation predictions of M1, M3 and their mean exactly, and the chain
predict -> mean -> `mirna_eval evaluate --threshold 0.5` runs (ROC-AUC 0.8725 at threshold 0.5; verified after D12). `mirtar.predict` takes several `--model` files and averages them.

## E9. Seed variance (`python scripts/seed_variance.py`, `results/<split>/seed_variance.csv`)
The data split is fixed; only the model seed changes. Validation ROC-AUC:

| Model | seeds | mean | sd | range |
|---|---|---|---|---|
| M1, stratified | 5 | 0.8658 | 0.0011 | 0.8647-0.8675 |
| M3, stratified | 3 | 0.8591 | 0.0023 | 0.8566-0.8611 |
| mean of M1 and M3, stratified (same seed) | 3 | 0.8716 | 0.0018 | 0.8695-0.8728 |
| M1, group | 5 | 0.8460 | 0.0015 | 0.8444-0.8482 |

Seed noise (sd 0.001-0.002) is smaller than the gap between M1 and M3 (0.007) and
a little smaller than the gap between the mean and M1 (0.005-0.006), so that gap is
not a seed artefact; but it is not distinguishable from the sampling noise of
the validation set (E6). The five M1 seeds share the same stopping set, so
this sd understates the variation of a different split. Seed 0, used for all
other tables, is the best of the five M1 seeds. M3 on `group` and M2 have one
seed only.

## Not done yet
- M2 on the `group` split, M2 out-of-fold predictions, several seeds for M3 on `group` and for M2.
- Two-way clustering (miRNAs and sites together) in the bootstrap.
- Hyperparameter tuning (all settings are first guesses; see `decisions.md`).
- The final test evaluation (see README, test set policy).
