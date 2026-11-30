# Protocol: what T1 measures and how every run is scored

> Last verified against the code: `9c193aa`, 25 Nov 2026. Protocol version: `mffer.train.PROTOCOL = 4`.

## The question

**T1: which model is carried into federated learning?** Model A (our multi-task CNN, config `t1_a`) against
model B (Mocanu et al. 2023 on frozen encoders, config `t1_b`), centralised, on the V2 data (CREMA-D +
RAVDESS), three actor splits each. The winner is the model with the higher mean **validation** `val_score`
over the splits; test is reported but does not pick the winner ([ADR 0026](adr/0026-protocol-4-selection-score.md)).

**Decided 26 Nov 2026 ([ADR 0028](adr/0028-t1-winner-model-a.md), amending 0026's winner rule): model A.**
Final numbers of every test, with standard deviations: [results.md](results.md).

| Mean over splits 0, 1, 2 | Model A | Model B |
|---|---|---|
| `val_score` (per split) | **0.707** (0.717 / 0.678 / 0.726) | **0.752** (0.731 / 0.761 / 0.765) |
| test score | 0.694 | 0.707 |
| Size per FL update | 1.2 MB | 52 MB, plus ~95 M frozen encoder parameters per kiosk |
| Inference | 3.5 ms per clip | 6–9 ms per clip before the encoders |

B leads on validation, mostly on RAVDESS (2 validation actors per split), and the lead shrinks to 0.014 on test.
For kiosks, size, communication and inference time weigh more, so the author chose A.

### Augmented variants ([ADR 0029](adr/0029-augmentation-as-a-t1-variant-of-both-models.md))

Augmentation is a variant of **both** models, so the A-vs-B comparison stays fair: **T1.1** = `t1_a` and `t1_a_aug`,
**T1.2** = `t1_b` and `t1_b_aug`, all on splits 0–2 under protocol 4 and reported next to each other. The rule is
model A's video augmentation (ADR 0021): per clip, one horizontal flip (p 0.5) and one random 200–224 px square crop
resized to 224, the same for every frame. Audio is never augmented. Validation and test always use clean inputs.

| | How it is applied |
|---|---|
| A + aug | on the pixels, fresh for every clip and epoch (`pipeline.augment`) |
| B + aug | B never sees pixels while training (frozen encoders), so the encoders are run again on 4 augmented views of each clip, stored as `mocanu-view<k>.h5`; each epoch each clip takes one of the 5 views (clean + 4). Weaker than A's, and reported as such |

ADR 0026's rule (highest mean `val_score`) picks **within** A. **Result: A + aug.**

| Mean over splits 0, 1, 2 | `t1_a` | `t1_a_aug` |
|---|---|---|
| `val_score` | 0.707 | **0.747** |
| test score | 0.694 | 0.728 |

So T3a, T5 and T3b use model A with `augment: true` (their configs set it).

| | Model A (`t1_a`) | Model B (`t1_b`) |
|---|---|---|
| Preset | `d2` | `mocanu` |
| Inputs | MFCC 13 × 100 of the speech; 10 aligned faces 224 × 224 | Frozen 3D ResNet-101 video features (6, 49, 2048); frozen ResNet-18 spectrogram features (6, 512) |
| Heads (trained) | displayed emotion, perceived emotion, displayed valence, displayed intensity, perceived intensity | displayed emotion (+ embedding for the metric loss) |
| Valence | its own head | read off the predicted emotion (`metrics.predictions_table`) |
| Trained parameters | 0.30 M | 12.9 M |

Details of both models: [models.md](models.md).

## Data and splits

- One clip index, `processed/v2/clips.csv`: 7,442 CREMA-D + 1,056 RAVDESS clips, CREMA-D's label schema
  ([data.md](data.md)).
- **Three frozen actor splits** `splits/v2/split_{0,1,2}.json`. Split *i* = V1 split *i*'s CREMA-D actors
  (63 / 9 / 19 train / val / test) + RAVDESS's 24 actors by the same sex-stratified 70/10/20 rule with seed *i*
  (18 / 2 / 4). Train, val and test actors are disjoint (asserted on load).
- RAVDESS has only 2 validation actors (88 clips) per split, so its half of `val_score` is noisy.

## Training protocol (identical for every configuration)

All values come from `mffer.train.DEFAULTS`; a config can override them, the T1 configs don't.

| Item | Value | Where |
|---|---|---|
| Optimiser | Adam, learning rate 1e-4, batch 16, float32 | `models.compile_model`, `DEFAULTS` |
| Budget | at most 150 epochs | `DEFAULTS["max_epochs"]` |
| Early stopping | patience 10 on `val_score`, never before epoch 20 | `train.should_stop`, [ADR 0023](adr/0023-minimum-epochs-before-early-stop.md) |
| Monitor | `val_score` (higher is better) | `metrics.SCORE`, `train.ValScore` |
| Seed | weight-init seed = split id (`--seed` overrides); every other seed derives from it | `models.derive_seed` |
| Loss weights (A) | 1.0 per classification head, 0.2 per intensity head, divided by the head's label coverage on the training rows (0 for a head with no label there) | `ModelSpec.loss_weights`, [ADR 0006](adr/0006-masked-heads-coverage.md) |
| Missing labels | sample weight 0 (perceived labels and age on RAVDESS, tied CREMA-D votes, intensity outside IEO / neutral) | `pipeline.encode_labels` |
| Device | CPU on macOS, CUDA on Linux/WSL2; recorded; resumed only on the same device | `mffer.device`, [ADR 0015](adr/0015-cuda-allowed-metal-not.md) |
| Determinism | op determinism on; same commit + data + seed + device + packages = bit-identical run | [ADR 0016](adr/0016-deterministic-ops.md) |

## The selection score

```
val_score = mean( mean(CREMA-D valence F1, RAVDESS valence F1),
                  mean(CREMA-D emotion F1, RAVDESS emotion F1) )
```

Macro-F1 of the displayed labels on the validation actors (`metrics.score`). Averaging over corpora first keeps
the 7× larger CREMA-D from deciding it; macro-F1 because always answering "negative" scores ~68% valence
accuracy but only ~27% macro-F1. Every epoch's `epochs.csv` row has `val_score` and its four parts
(`val_cremad_displayed_valence_macro_f1`, …).

## Test once

The test actors are read exactly once, after training, with the best epoch's weights (`train.score_test`,
[ADR 0003](adr/0003-test-once-val-selected.md)). Configs with `score_test: false` (the smoke configs) never read
test and write `val.json` instead.

## What a run records

`runs/<config>-s<split>-<yyyymmdd-hhmm>/`:

| File | Content |
|---|---|
| `config.yaml` | the config merged with `DEFAULTS` (so the protocol used is in the run) |
| `meta.json` | split, seed, git version, TF/Keras versions, machine, device, GPU, parameters, label coverage, applied loss weights, training minutes, inference ms per clip |
| `audio_stats.json` | MFCC normalisation statistics of the training rows |
| `epochs.csv` | one row per epoch: train and val losses and metrics, `val_score` and its parts |
| `best.weights.h5`, `last-NNN.keras` | best epoch's weights; the resume point after NNN epochs |
| `predictions.csv`, `test.json` | test predictions per clip; best epoch, epochs run, val at best, test metrics (overall, by sex, by corpus, `score`) |

## After T1: T3a, T3b, T5 ([ADR 0027](adr/0027-v2-federated-and-new-kiosk-tests.md)) and T6 ([ADR 0030](adr/0030-t6-zero-shot-on-meld.md))

Same data, splits and protocol 4 as T1, with model A + aug (preset `d2`, `augment: true`; the T1.1 winner).
Run in the order T3a, T5 (both directions), T3b (k = 2, 5, 10), then T6; all finished on 27 Nov 2026
(results: [results.md](results.md)). T6 chose **T3b k = 2** (`t3b_k2_a`, mean val score 0.719). T3a keeps per-client audio
normalisation ([ADR 0008](adr/0008-per-client-normalisation.md)) and T3b keeps the actor-only split, as decided
on 26 Nov 2026. B's federated variant is not run (ADR 0028). Every run of every test records its
costs: parameters, bytes per update and rounds (federated), and inference ms per clip.

| Test | Config | Setup | Compared with | Measures |
|---|---|---|---|---|
| **T3a** | `t3a_fedavg_*` | `mffer.federated`, `partition: corpus`: client 1 = CREMA-D's 63 training actors (5,152 clips), client 2 = RAVDESS's 18 (792) | T1, same val/test actors | the cost of keeping each kiosk's data on the kiosk (real non-IID) |
| **T3b** | `t3b_k{2,5,10}_*` | `partition: actor`: whole actors of both corpora dealt at random within sex (seed = split id) | T3a (k = 2), and across k | non-IID cost (near-IID control); more, smaller kiosks. At k = 10 one split-0 client has no RAVDESS actor |
| **T5** | `t5_cremad_to_ravdess_*`, `t5_ravdess_to_cremad_*` | `mffer.train` with `corpus: {train: X, test: Y}`: trains and selects on corpus X's actors of the split only, tests on Y's test actors (`train.corpus_rows`) | T1's score on Y | the price of having no data from that kiosk. RAVDESS → CREMA-D selects on 2 val actors and trains on 792 clips: weak and noisy by design |
| **T6** | `t6_meld` | `mffer.evaluate`: among T3a and T3b k = 2, 5, 10, the config with the highest mean `val_score` over splits 0–2 (validation only); each of its 3 split runs scored once, with its best weights and pooled audio statistics, on all of MELD's test split (2,610 utterances) | the same runs' V2 test scores | transfer from the studio to uncontrolled footage (natural expressions, side angles, noise, several faces): a proxy for a store, not a measurement of one |

**T6 labels (MELD):** neutral, joy, sadness, anger, fear, disgust → NEU, HAP, SAD, ANG, FEA, DIS; surprise has no
class here, so its emotion and valence are masked. Primary valence comes from the emotion (`cremad.VALENCE`, the
definition the model was trained on); MELD's own annotated sentiment is reported as a second valence measure
(`test.valence_vs_sentiment`), on every clip including surprise. No intensity or perceived labels. MELD gives no
speaker box, so the largest face is taken, which is not always the speaker (`face_share` per clip). Audio sees an
utterance's first 4 s of speech; the 10 frames span the whole utterance.

In a federated run one round is one local epoch on every client; `epochs.csv` has one row per round and the same
stopping rule applies to rounds. In T5, `val_score` covers the training corpus only (the validation actors of the
other corpus are not used).

## Which runs count

`mffer.report.load_runs` gives every run directory a status: **counted** = the latest finished run per
(config, split) on CPU or CUDA under protocol 4 with monitor `val_score`; older ones are *superseded*;
runs of an older protocol or monitor are *invalid*; Metal runs are *invalid (GPU)*; runs without `test.json` are
*incomplete*, or *dev (val only)* when they wrote `val.json`. `results.html` uses the same rule.
