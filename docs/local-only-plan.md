# Local-only results: plan and steps

**Status:** code ready. The real models haven't been scored yet. Run the steps below on the PC that trained the
V2 runs (RTX 4080, WSL2): it has the weights and `processed/v2`.

## Goal

Does each T3a client (one per corpus) do better with FedAvg than when it trains alone? Compare the local-only and
T3a models on the **same test actors of that client's corpus**, with emotion and valence reported separately.

**No training is needed.** Each T5 model was already trained on just one T3a client's data. T5 only tested it on
the *other* corpus, so its saved predictions can't answer this question. We score the same weights on their
*own* corpus.

| Local-only model | Weights from | T3a client |
|---|---|---|
| `local_cremad_a` | `t5_cremad_to_ravdess_a` | 0 |
| `local_ravdess_a` | `t5_ravdess_to_cremad_a` | 1 |

That makes six models: two corpora × splits 0, 1 and 2.

## Code changes

| File | Change |
|---|---|
| `scripts/score_local.py` | New. Checks all six models, then scores them and writes the new runs |
| `scripts/results_summary.py` | Adds the two `local_*` configs to `docs/results.md` |
| `tests/test_score_local.py` | New. Tests the checks and the writing step with made-up data |
| `docs/local-only-plan.md` | This file |

Training, federated and T6 code, configs, splits and existing runs don't change.

## Checks

All six models must pass before the script writes anything:

1. There is exactly one T5 run and one T3a run for each model, with every file the script needs. There are no
   `local_*` runs yet.
2. T5 and T3a use the same model config, batch size and stopping rule, and the seed is the split number.
3. T5's training rows are exactly the client's (`splits.client_rows`), and the clip counts match both `meta.json`
   files.
4. T5's `audio_stats.json` matches the client's `audio_stats_c<k>.json`, and the statistics recomputed from the
   training rows.
5. **The weights are the right ones:** they reproduce T5's saved `predictions.csv` on the other corpus. Clips,
   labels and predicted classes must match exactly, and predicted intensities to within 0.001.
6. The new test clips and labels are the same as T3a's for that corpus.

## Steps

Run these from the `mffer-exp` folder that has the weights. If `git status` shows local changes, **don't discard
them**. If they stop you switching branch, stop and ask.

```bash
git status
git fetch
git switch local-only-eval
conda activate mffer

python -m pytest -q tests/test_score_local.py    # 7 passed
python scripts/score_local.py --check            # writes nothing
```

The check should show `device: cuda` and end with `all six models passed; nothing written (--check)`. **Only then**
run:

```bash
python scripts/score_local.py                    # repeats the checks, then writes 6 run folders
python scripts/results_summary.py
git diff docs/results.md                         # should only add local_* rows
```

Each table in `docs/results.md` should gain two `local_*` rows, and no other rows should change. Then commit the
results:

```bash
git add -f runs/local_cremad_a-s* runs/local_ravdess_a-s*    # -f because runs/ is in .gitignore
git add docs/results.md
git diff --cached --name-only                    # 37 files, no .h5 or .keras
git commit -m "results: local-only test predictions"
git push
```

The 37 files are `docs/results.md` and six files for each run: `predictions.csv`, `test.json`, `meta.json`,
`config.yaml`, `epochs.csv` and `audio_stats.json`. `epochs.csv`, the best epoch and the validation scores come
from the T5 run. `meta.json` records it as `source_run`. **No weights are copied or committed.**

## If something fails

- **`CHECK FAILED`:** nothing was written. Send the full message. Don't edit or skip the check, rename runs or
  retrain some of the models: the six would no longer be comparable.
- **The saved predictions aren't reproduced:** first make sure the device is `cuda` and the environment has
  TensorFlow 2.19.1 and Keras 3.15.1, as in T5's `meta.json`. If they match, the weights, features or scoring code
  may have changed. Retraining would be a separate decision.
- **`local-only runs already exist`:** the script has already written its runs. Don't run it again. If you're not
  sure they're complete, ask before deleting anything.
- **Other rows in `docs/results.md` change:** don't commit. Send the diff.

## Reading the results

Report every split, whichever way the results go. Local-only and T3a models share their training clips, test
clips and architecture, but the comparison covers **the whole training setup**, not just weight averaging:

| | Local-only | T3a |
|---|---|---|
| Best epoch or round chosen on | the client's own corpus | both corpora |
| Audio statistics, training | the client's own | each client's own |
| Audio statistics, validation and test | the client's own | pooled across clients |
| Adam | keeps its state between epochs | reset for each client every round |

The results apply only to one client per corpus, not to T3b's random-actor clients. RAVDESS has only two
validation actors and four test actors per split.
