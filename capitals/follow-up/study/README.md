# Which evidence survives a correction?

Shuyi Yin · Follow-up to [What Was Left to Fill?](https://aegisherit.github.io/what-was-left-to-fill/#capitals) · December 2026

[Read the results and worked cases](https://aegisherit.github.io/what-was-left-to-fill/capitals/follow-up/). All records are simulated. A ranking model chooses one short table from a shared list, using only information available before a source correction. A deterministic reader then compares its judgments with the full record. There is no image input or free-form generation.

**Download the [replication archive](https://aegisherit.github.io/what-was-left-to-fill/capitals/follow-up/replication.zip) for the runnable directory.** This source browser shows the main scripts. The archive contains their inputs, the historical code and the model configuration.

## Check the scores without a model

Run commands from the folder containing this file. Use Python 3.12 with assertions enabled. The first three commands need only the standard library.

```sh
python3 -B recheck.py
python3 -B archive/rebuild.py
python3 -B inspect_case.py X001a
```

The independent reader checks all 82,944 selections on X and Y, including historical controls. It compares 20,736 per-family rows for 48 methods and 96 totals. The second command checks the original 1,296 published notes. For the first consistent win and loss, see results/examples.json and replace X001a with the corresponding ID. To reconstruct the main intervals from the group counts, install NumPy 2.3.5 and run `python3 -B contrasts.py`.

## Refit from scratch

Keep a fresh copy for comparison. The following commands regenerate inputs, overwrite study outputs, and refit all 36 matched models and six numerical linear solutions. The three previous BERT models serve only as frozen historical controls.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r requirements.txt
bash reproduce.sh
```

Tested with CPython 3.12 and PyTorch 2.7.1+cpu on Linux. Use the platform-specific PyTorch 2.7.1 wheel if needed. The first step of reproduce.sh verifies the original Google checkpoint, fetching it from the pinned Hugging Face revision if absent. It requires no API key. The training and scoring scripts run offline. For an offline machine, install the dependencies in advance and supply base/model.safetensors as described in NOTICE.txt and get_base.py. Each run records its own digests. Floating-point kernels, model file metadata and library builds can vary. Compare selections and counts first.

## What is matched?

* R contains 108 calibration families. D contains 216 training families with 4,869 candidate tables. V has 54 families. Groups stay intact. Random seeds 11, 23 and 37 vary the order of groups. Both models get the same candidate list, same 16 pre-correction statistics, same preferences for each objective, same shuffles, same Adam readout settings, no dropout and 24 updates. Each epoch contains eight batches of 27 groups.
* The linear ranker sees counts. BERT-Tiny sees the same counts as name–value tokens, 34 tokens including delimiters. Both pretrained layers and the active embedding rows are fine-tuned. The readouts start at zero. The head learning rate is 0.01 and encoder learning rate is 0.00025. Head penalty is 0.01 times the squared norm. Gradient norm is clipped at 1. The systems differ in pretraining, representation and optimization dynamics. Equal updates do not imply equal compute or convergence.
* Selection uses only V. Maximize corrected pairs, then corrected histories, then initial histories, breaking remaining ties in favor of the earliest of three epochs. The plan and selected files are hashed before generating X and Y. This local order check is not an external preregistration. Prior results on the same simulator informed the design.
* X and Y are new simulation draws, each with 216 four-history families. X always has a newly discovered copy whose parent concerns the wrong bay and is withdrawn, plus a separate forward date correction across a repair cutoff. Y uses the original test mixture. T and N are historical benchmarks. H and U are old draws used for overlap checks. checks/splits.json compares sorted direct-source tuples (property, year, value, uncertainty), ignoring IDs. A new draw from this generator does not establish performance on real archives.

## What changes between objectives?

A lower training cost gives a preferred candidate. A signed preference contributes a weighted logistic ranking loss. The Brier score comes from a calibrated reader predicting four possible states of each property. It is used to construct labels. It is not the held-out metric. The five main experiments are as follows.

1. **base** prefers a larger number of exact readings across the initial and corrected stages. The original BERT preference recipe balances informative histories.
2. **brier** prefers the lower mean multiclass Brier score over the three properties and two stages.
3. **cited** prefers the lower value of Brier + 0.25 × (1 − coverage). A property counts as covered only when every eligible independent source for it is kept, including the empty-set case. Coverage is averaged over properties and stages.
4. **single** adds preferences for full corrected recovery in one history to the cited loss.
5. **paired** adds preferences for full corrected recovery in both histories to the cited loss. The two candidate scores are summed for training. At inference each history is always handled alone.

**bundle** is a sixth, supplemental control. On the very same 51,552 sampled comparisons of two-table alternatives, prefer the larger mean number of successes. This separates one success from zero on 987 extra draws. It retains the same total weight for the added term as paired. See checks/terms.csv and check_bundle.py. Ties contribute no loss. The main objectives retain their own training weights and proportions of ties, so an objective contrast includes these changes. No claim of an isolated effect of one scalar coefficient is intended.

## Scoring and uncertainty

For the 1967 judgment, each table has five shared columns for rim measurements, three leaves, five leaves, iron and bronze. At most 30 alphanumeric runs count toward the budget. Compare against the archive after the same edits to both. The three judgment digits refer to rim, leaves and backing. 0 indicates insufficient evidence, 1 the first alternative (low, three, iron), 2 the second (high, five, bronze), and 3 conflict. A history passes only if all three match. k correct histories within one family yield k(k−1)/2 correct pairs out of six.

The primary outcome is the X corrected pair pass rate averaged across all three seeds. For each contrast compute differences on the same families. Draw 216 whole families with replacement 10,000 times (seed 612092), preserving all models and seeds. Intervals use percentiles 2.5 and 97.5. They are pointwise and conditional on the fitted seeds. A CI crossing zero cannot establish equivalence. Seed ranges summarize order sensitivity separately. Y is a secondary check. Never count overlapping pairs or the three seeds as independent test families.

## Files

* plan.json is the active design. prior_protocol.json records the older study only. archive/ preserves the original data, training code, models and scoring rules. previous/ contains historical checkpoint information.
* generate.py, labels.py, audit_rewards.py and check_bundle.py reconstruct inputs and training targets. match.py trains both systems. linear.py fits L-BFGS controls. freeze.py records selected checkpoints. make_test.py and predict.py lock choices before evaluate.py reads test corrections.
* results/scores.csv, ranges.csv and groups.csv give raw totals by run, seed ranges and family counts. means.csv, byseed.csv and contrasts.csv cover the five main objectives. supplement.csv compares paired with bundle. Columns ending in pct are percentages. Columns ending in pp are differences in percentage points. A contrast takes the left side minus the right.
* results/paths.csv changes the model and objective in both orders. benchmarks.csv includes the historical and converged controls. ablation_contrasts.csv rescores unchanged X notes with subsets of edits. These are diagnostic comparisons. examples.json records the lexicographically first unanimous switches, alongside all qualifying IDs.
* checks/ contains logs, the frozen design and prediction manifests. models/*.json records selected epochs, validation scores, parameter changes and per-model digests. To recreate the binaries use reproduce.sh. A file listed in a training manifest may be regenerated rather than shipped in a reduced distribution.

## Run log and integrity

The inventory is 36 matched fits, six converged linear fits, two historical linear selectors, three historical BERT checkpoints and the fixed rule. The first inference pass stopped before saving predictions because a count assertion expected 46 scored models instead of 47, excluding the fixed rule. The original inference file and manifest are in checks/initial/. Only the count and its comment changed in predict.py. The plan, training, input files and model digests were unchanged. All checkpoints were scored again before opening the test notices for scoring.

The recorded run parallelized the 21 BERT checkpoints across CPU workers using forecast_parallel.py and assembled them with assemble.py. Each worker evaluated the same 192-row batches. The first batch of every checkpoint was recomputed and checked for exact equality. A separate comparison against the full word embedding table gave a maximum absolute difference of zero on the first batch of the first matched BERT checkpoint. The compact token numbered zero is the start token. There is no padding. The standard reproduce.sh runs the equivalent sequential predict.py, avoiding any dependence on a cache.
