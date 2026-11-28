# mffer-exp — experiments for the WorldCIST'27 paper

Code for the experiments of *Federated Multimodal Multi-Task Emotion Recognition for Emotion-Aware Retail
Assistants*. The paper's LaTeX lives next door in `../mffer-worldcist27/`.

> Last verified against the code: `9c193aa`, 25 Nov 2026.

## What this repository does now

A retail kiosk assistant (ITEA CAPE) reacts to a customer's emotional state from face and voice, data that
should stay on the kiosk. The repository is at **V2, protocol 4**:

- **Data (V2, [ADR 0024](docs/adr/0024-v2-data-contract.md)):** CREMA-D (7,442 clips, 91 actors) and RAVDESS
  (1,056 clips, 24 actors, the 6 shared emotions) in one clip index. Audio and frames are taken inside the
  speech; faces are aligned and lighting-normalised.
- **T1 (decided 26 Nov 2026, [ADR 0028](docs/adr/0028-t1-winner-model-a.md)):** which model goes on to federated
  learning? **Model A**, chosen for size and inference time over B's validation lead:
  - **Model A:** our multi-task CNN (preset `d2`: MFCC audio + deep visual CNN/BiLSTM + modality gates), trained
    from scratch.
  - **Model B:** Mocanu et al. (2023)'s attention model on frozen pretrained encoders
    ([ADR 0025](docs/adr/0025-model-b-mocanu-frozen.md)), single task (emotion).
  - Result (mean over 3 splits): `val_score` A 0.707, B 0.752; test A 0.693, B 0.707. A has 0.30 M parameters
    (1.2 MB per FL update, 3.5 ms per clip); B 12.9 M trained (52 MB per update) plus ~95 M frozen encoder
    parameters per kiosk. `val_score` is the mean of valence and emotion macro-F1, each averaged over CREMA-D and
    RAVDESS ([ADR 0026](docs/adr/0026-protocol-4-selection-score.md)).
  - **Augmented variants** ([ADR 0029](docs/adr/0029-augmentation-as-a-t1-variant-of-both-models.md)): T1.1 = A and
    A + aug (`t1_a_aug`), T1.2 = B and B + aug (`t1_b_aug`), same flip/crop rule on the faces, audio unchanged.
    **A + aug won T1.1** (mean `val_score` 0.747 vs 0.707; test 0.728 vs 0.693), so the tests below use model A
    with `augment: true`.
- **After T1** ([ADR 0027](docs/adr/0027-v2-federated-and-new-kiosk-tests.md)), model A + aug only, in this order
  (queued after `t1_b_aug`):
  - **T3a:** FedAvg, one client per corpus (CREMA-D kiosk, RAVDESS kiosk): the cost of keeping each kiosk's data on it.
  - **T5:** new kiosk: train on one corpus, test on the other's test actors, both directions (centralised).
  - **T3b:** FedAvg, k = 2, 5, 10 clients of random whole actors from both corpora: near-IID control.
- **T6** ([ADR 0030](docs/adr/0030-t6-zero-shot-on-meld.md)): the best federated model (highest mean validation score among T3a and T3b
  k = 2, 5, 10) scored **zero-shot on MELD's test split** (TV dialogue from *Friends*: natural speech and faces, a
  proxy for a real store). MELD is never trained on, tuned on or used for selection. Runs after T3b.
- **Costs** (parameters, MB per update, rounds, inference ms per clip) are recorded by every run of every test.

Every reported number must be traceable to one run directory produced by this code.

Non-goals: the recommender, the chatbot and real kiosk deployment; privacy beyond keeping raw data on the
client (no differential privacy, no secure aggregation).

> **Legacy (V1) code is still in the repository:** `configs/runs/`, `configs/dev/`, `./run b0|u1|…|l1`,
> `./run dev`. It runs the CREMA-D-only V1 experiments under an older protocol. Its runs do not count for the
> paper and `./run` asks for confirmation before starting one. See [docs/legacy.md](docs/legacy.md).

## Quick start

Full machine setup (conda, CUDA/WSL2, data download, feature extraction): **[docs/setup.md](docs/setup.md)**.

```bash
./run t1a          # T1 model A on splits 0, 1, 2   (./run t1a 0 for split 0 only)
./run t1b          # T1 model B on splits 0, 1, 2   (done; needs mocanu.h5, see docs/setup.md)
./run resume runs/<run-dir>                 # continue an interrupted run
python -m pytest -q tests                   # 61 invariant tests
```

`./run` uses the `mffer` conda environment itself (no need to activate it), writes one run directory per split
`runs/<config>-s<split>-<yyyymmdd-hhmm>/`, logs to `runs/_logs/`, and refreshes `results.html` after each run.
The augmented T1 variants, T3a, T3b and T5 have no `./run` target; run them per split directly:

```bash
python -m mffer.train configs/v2/t1_a_aug.yaml --split 0                 # T1.1, A + aug
python -m mffer.train configs/v2/t1_b_aug.yaml --split 0                 # T1.2, B + aug (needs mocanu-view1..4.h5)
python -m mffer.federated configs/v2/t3a_fedavg_a.yaml --split 0         # T3a (also t3b_k2_a, t3b_k5_a, t3b_k10_a)
python -m mffer.train configs/v2/t5_cremad_to_ravdess_a.yaml --split 0   # T5 (also t5_ravdess_to_cremad_a)
python -m mffer.evaluate configs/v2/t6_meld.yaml                         # T6: picks the model, scores all 3 splits on MELD
```

Dev check of the V2 pipeline without touching test: `python -m mffer.train configs/v2/smoke_a.yaml --split 0`
(or `smoke_b.yaml`): 2–3 epochs, validation only.

Comparing runs: read `docs/results.md` (final tables), open `results.html`, or read `val_score` at the best epoch in each run's `test.json`
(`val_at_best`). The paper tables of `python -m mffer.report` do not cover T1 yet (see
[docs/architecture.md § report](docs/architecture.md#mfferreport)).

## Documentation

| Page | What it explains |
|---|---|
| [docs/setup.md](docs/setup.md) | New machine: environments, CUDA/WSL2, datasets, V2 features, model B features, determinism |
| [docs/protocol.md](docs/protocol.md) | T1: question, splits, selection score, stopping rule, test-once, what a run records, which runs count |
| [docs/results.md](docs/results.md) | Final V2 results (all runs finished 27 Nov 2026): scores per test, per corpus and head, and costs, mean ± sd over splits 0–2 |
| [docs/data.md](docs/data.md) | Labels, the V2 index, media preprocessing, features, splits, the input pipeline (function level) |
| [docs/models.md](docs/models.md) | Model A presets and layers, model B (Mocanu) layers and loss, compilation, seeds (function level) |
| [docs/architecture.md](docs/architecture.md) | C4 diagrams and function-level tour of train, federated, metrics, report, device |
| [docs/legacy.md](docs/legacy.md) | V1 code still in the repo: what it is, why not to run it, how it is guarded |
| [docs/explainer.html](docs/explainer.html) | One-page visual explainer: T1 design, code map, model diagrams (for co-authors) |
| [docs/adr/](docs/adr/README.md) | Architecture Decision Records: why each protocol and design decision was made |

## Repository layout

| Path | What |
|---|---|
| `run` | One command per experiment: `./run t1a`, `./run t1b`, `./run resume …` (legacy targets guarded) |
| `mffer/data/cremad.py` | CREMA-D clip index and the definition of every label (also the base of V2) |
| `mffer/data/v2.py` | V2: CREMA-D + RAVDESS index, frozen V2 splits, model A's features (`features.h5`) |
| `mffer/data/media.py` | V2 media preprocessing shared by A and B: speech interval, frame picks, face alignment, CLAHE |
| `mffer/data/features.py` | V1 CREMA-D features (`cremad.h5`, `logmel.h5`); `cremad.h5` is not read by V2 runs |
| `mffer/data/splits.py` | Actor-grouped, sex-stratified splits; federated client partitions (`iid`, `actor`, `corpus`) |
| `mffer/data/pipeline.py` | `Cremad` dataset reader and the `tf.data` pipeline: normalisation, masks, batches |
| `mffer/models.py` | One model builder: model A presets (`d2` …) and model B (`mocanu`) |
| `mffer/train.py` | Centralised training: protocol 4 stopping rule, checkpoints, exact resume, test once; T5's `corpus:` train/test split |
| `mffer/federated.py` | Flower simulation (T3a, T3b): FedAvg / FedProx, server-side validation, test once |
| `mffer/evaluate.py` | T6: picks the best candidate on validation only and scores its runs once on a never-seen dataset (MELD) |
| `mffer/data/meld.py` | T6 data: MELD test split index (V2 label schema), wavs (ffmpeg), features (same T0 contract) |
| `mffer/metrics.py` | Predictions table, `val_score`, accuracy, macro-F1 (by sex, by corpus), MAE |
| `mffer/report.py` | Run status (counted / superseded / invalid), ledger and paper tables from run directories |
| `mffer/baselines.py` | B0 majority-class baseline (V1, CREMA-D only) |
| `mffer/device.py`, `mffer/config.py` | Device policy (CPU on macOS, CUDA on Linux), paths and run configs |
| `configs/v2/` | **Current configs:** T1 `t1_a`, `t1_a_aug` (T1.1), `t1_b`, `t1_b_aug` (T1.2); T3a `t3a_fedavg_a`; T3b `t3b_k{2,5,10}_a`; T5 `t5_{cremad_to_ravdess,ravdess_to_cremad}_a`; T6 `t6_meld`; `smoke_{a,b}` |
| `configs/paths.yaml` | Dataset and output paths (`../data/...`, `runs/`, `../mffer-worldcist27`) |
| `splits/v2/` | **Current** frozen V2 splits (CREMA-D actors of `splits/split_*.json` + RAVDESS) |
| `splits/split_*.json` | V1 CREMA-D splits; still read, because V2 split *i* extends V1 split *i* |
| `scripts/extract_mocanu.py` | Model B's frozen features → `mocanu.h5` (PyTorch env `mffer-torch`) |
| `scripts/fetch_data.py` | Downloads and hash-checks RAVDESS (Zenodo) and the pretrained models; `--check` verifies only |
| `environment.yml`, `environment-torch.yml` | Conda envs: `mffer` (TensorFlow, training) and `mffer-torch` (pinned PyTorch, model B features) |
| `scripts/render_results.py` | `results.html`: scores per run, learning curves, confusion matrices |
| `scripts/results_summary.py` | `docs/results.md`: the final tables as text (in git; `results.html` is not) |
| `scripts/smoke_test.py`, `timing_pilot.py`, `lab_stability.py` | Environment check, step timing, CPU-vs-GPU stability lab |
| `notebooks/data_and_experiments.ipynb` | The one notebook: Part 1 CREMA-D EDA, Part 2 RAVDESS EDA (the non-IID evidence behind ADR 0024), Part 3 the V2 experiments (questions, naming, every test, live run status) |
| `scripts/ravdess_probe.py` | Zero-shot and Grad-CAM probes of V1 models on RAVDESS (notebook §2.9–§2.10) |
| `configs/runs/`, `configs/dev/`, `scripts/dev_summary.py` | **Legacy (V1)**, see [docs/legacy.md](docs/legacy.md) |
| `tests/` | 61 invariant tests (splits, pipeline, metrics, report, FL, determinism, resume, V2, MELD) |
| `runs/` | One directory per run (git-ignored); `runs/_archive/v1-20261125/` holds the archived V1 runs |

## Development

```bash
pipx install pre-commit        # macOS: brew install pre-commit; kept out of the mffer env (ADR 0013)
pre-commit install --hook-type pre-commit --hook-type pre-push
ruff check .                                    # lint (also on every commit)
conda run -n mffer python -m pytest -q          # tests (also on every push)
```

- **Commits:** [Conventional Commits](https://www.conventionalcommits.org). Commit **before** launching a run:
  `meta.json` records `git describe --dirty`, and a `-dirty` version cannot be rebuilt.
- **Docs follow the code:** a change to a module or config updates the docs page that describes it (the table
  above) **in the same commit**, and that page's "Last verified" line. A protocol or architecture change also
  adds or supersedes an ADR. The README describes the current state only; history lives in ADRs and git.
- **Tags** mark the code behind the paper: `worldcist27-submission`, `worldcist27-camera-ready`.
- **Nothing in the paper is typed by hand:** numbers come from run directories via `mffer.report`.
- **Anonymity:** no link to this repository in the submitted paper.
