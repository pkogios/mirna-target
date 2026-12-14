# Design decisions

Newest at the bottom. Each entry: what we decided, why, and what we gave up.

## D1. Three different kinds of model instead of one tuned model
The example is a 2D CNN on a grid of 16 ordered nucleotide pairs. We wanted
approaches that differ from it in *what knowledge they are given*:
M1 is told the biology explicitly (features), M3 is told only the pairing rules
(grid of pair types), M2 is told the least (two token sequences, plus a learned
attention bias per pair type). Comparing them shows how much of the performance
comes from prior knowledge and how much is learned.

## D2. Reverse the target so that duplexes lie on a diagonal
miRNA and target pair antiparallel. In the example both are 5'→3', so a stretch
of consecutive base pairs is an anti-diagonal. We reverse the target once, in
`mirtar/pairing.py`; every model and feature then uses the same convention.

## D3. Pair types instead of 16 pair channels (M3)
(A,U) and (U,A) are the same physical interaction for our purpose. Collapsing
the 16 ordered pairs to G:C / A:U / G:U / mismatch gives the network the
pairing rules instead of making it rediscover them from 6,512 examples.
Given up: any effect that depends on which strand carries which base.

## D4. The evaluator is a separate package with a file interface
`mirna_eval` imports nothing from `mirtar`. It reads `sample_id,probability` and
`sample_id,label` (the format of the example notebook), so it can score any
model, including ones from other groups. It refuses incomplete or malformed
prediction files instead of scoring a subset.

## D5. Two validation protocols
The brief requires 20% of the training file, and we reproduce the example's
split exactly (same rows) so numbers are comparable with it. In that split 188
miRNA seed families occur on both sides. We therefore also report a `group`
split in which validation families are unseen. The seed (nt 2–8) is used as the
family, computed from the sequence; the `noncodingRNA_fam` column is not read.

## D6. Single-sequence models as a shortcut check
The negatives are synthetic. If a model that sees only the miRNA or only the
target scored well, the labels would be predictable without any interaction and
all results would be suspect. See `docs/experiments.md` E1.

## D7. Thresholded metrics: chosen on validation for reports, 0.5 for the final test
Classes are balanced (50.2% positive), so balanced accuracy and Youden's J are
natural. For the validation reports the threshold is chosen on validation by
balanced accuracy and stored in `threshold.json`; the thresholded validation
metrics are slightly optimistic because it was selected on the same data.
The final test uses the fixed threshold 0.5 (rule of the shared repository:
validation chooses nothing; `scripts/final_test.sh`). ROC-AUC and PR-AUC do not
depend on a threshold.

## D8. Stacking on out-of-fold predictions
The ensemble weights are fitted on 5-fold out-of-fold predictions of the
training part. Since D10 (2026-12-11) each fold model stops early on its own
stopping set, carved out of that fold's fitting rows with the same rule as the
main run, so neither validation labels nor the held-out labels of the fold
choose its number of rounds (before, fold models reused the rounds of the main
run, which had been chosen on validation, and later on a stopping set that
overlapped the held-out rows of the folds; found by the Codex review).

## D9. Test set is read once
Nothing in the repository downloads the test file except
`scripts/download_data.py --test`. It is run once, with `scripts/final_test.sh`,
after models, the threshold (0.5) and the main model are committed. At freeze time
`docs/frozen_models.sha256` (sha256 of the two saved models) is committed, and the commit hash
and the sha256 of the test file printed by the script are recorded here. The script refuses to
run if the saved models differ from the recorded hashes, if the worktree is not clean, or if
`results/test/` already exists. Not frozen yet.

## D10. Early stopping on an inner stopping set, never on validation
Until now M1 (LightGBM), M2, M3 and the example CNN stopped training at the round
with the lowest loss on the validation set, the same set their scores are
reported on, so those scores were mildly optimistic, and the out-of-fold models
(and therefore the ensemble weights) reused a number of rounds chosen with
validation labels. Now 10% of the training part is set aside as a stopping set
(`splits.early_stopping_split`). It holds out whole groups: similar target
sites (the rule of D11) for the `stratified` split, seed families for `group`.
A stopping set that shares sites with the fitting part would reward recognising
sites, the very thing D11 checks; holding out whole site groups is also the
rule of the shared repository (Vasilis, 2026-12-11). The model is fitted on the
other 90% and stopped on that 10%; the validation set is only predicted, once,
at the end.
Models without early stopping (seed rule, k-mer models) still use the whole
training part. Given up: the final models see 10% fewer pairs. No refit on the
whole training part, to keep the run time and the protocol simple.

## D11. Site-grouped cross-validation (rule fixed before running)
The same 50-nt site occurs in many rows, as a positive for one miRNA and a
negative for others (found by Vasilis in miRNA-target-pairs PR 4: 75% of the
training rows and 75% of the validation rows share their site with a training
row). A model that recognises sites could score well on our random validation
set and worse on the official test set (chromosome 1 sites). Our `group` split
does not catch this, because it groups by miRNA family, not by site.
Check: 5-fold out-of-fold predictions inside the training part with the usual
folds and with site-grouped folds (similar sites on one side, the rule and code
of Vasilis' `src/grouped_cv.py`, copied into `mirtar/sites.py`).
**Rule, written before any number was seen:** a model gains from site
memorisation if its mean site-grouped ROC-AUC is more than 0.02 below its mean
ROC-AUC with the usual folds. As a report only, the validation rows are also
split into "site in training part" and "new site" (`mirtar.site_check`).

## D12. Seed and 6-mer search over all registers that exist (found by the reviews of 2026-12-11)
The 7-nt seed (miRNA positions 2-8) fits in 50 - 7 + 1 = 44 positions of the
target; `features.SEED_OFFSETS` was 43, so a seed match at the very end of the
target was never seen (`site_type` returned "none"). A second review found the
same for the 6-nt sites (positions 2-7 and 3-8), which fit in 46 positions (one
more on each side of the 7-nt range). Both fixed, with tests for each end of the
target. The loader now also refuses miRNAs shorter than 8 nt (no complete
seed), instead of failing inside the feature code. M1, `seed_rule`, the M1
ablations and the ensembles were run again (E7).

## D13. What the validation set was and was not used for (stated honestly)
Not used to stop training (D10) or to fit ensemble weights (D8). It *was* used,
before D10 and the review, to look at scores while designing: it showed that M2
fits poorly and led to two redesigns of M2, it suggested the plain mean of M1 and
M3 as the main model (E6), and the decision thresholds of `threshold.json`
are chosen on it (D7). So validation scores are not a clean estimate of
the final score. What protects the final test: the main model (mean of M1 and M3)
and the fixed threshold rule are named here and in the README *before* any test
run, the main choice was re-checked with cross-validation inside the training
part without validation labels (E8), and hyperparameters were not tuned on
validation at all (all settings are first guesses; no search was run). The
paired comparisons in E6 are descriptive, not tests: the reference model was
chosen after validation scores were seen, 44 (stratified) and 36 (group) p-values are printed with
no correction, and the thresholded metrics in them use thresholds chosen on the
same data. They resample miRNAs together, which is the part that makes them
honest about the dependence between rows.

## Open questions for the team
- M2 fits poorly (experiments E5; cause unknown). Keep it as a documented weaker model, try a
  learning-rate schedule / longer training on ARIS, or replace it?
- Add RNA duplex energy (ViennaRNA) to M1? Needs an extra dependency.
- Pretrained RNA language model embeddings as a fourth model (stretch goal).
