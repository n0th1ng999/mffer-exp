# Architecture (C4) and a tour of the training code

> Last verified against the code: `9c193aa`, 25 Nov 2026.

## Level 1 — System context

```mermaid
flowchart LR
    R["👤 Researcher<br/><i>writes configs, launches runs,<br/>reads results</i>"]
    S["<b>mffer-exp</b><br/>prepares V2 data, trains and evaluates<br/>models A and B, centralised and federated"]
    C[("CREMA-D<br/>GitHub, git-lfs<br/>7,442 clips, 91 actors")]
    V[("RAVDESS<br/>Zenodo<br/>1,056 clips used, 24 actors")]
    W[("Pretrained weights<br/>3D ResNet-101 (Kinetics-700),<br/>ResNet-18 (ImageNet), YuNet")]
    P["Paper project<br/>../mffer-worldcist27"]
    G["CPU (macOS) or<br/>NVIDIA GPU (CUDA)"]

    R -- "configs, ./run" --> S
    S -- "results.html, ledger" --> R
    C --> S
    V --> S
    W -- "model B features,<br/>face detection" --> S
    S -- "tables, figures" --> P
    S -- "training" --> G
```

## Level 2 — Containers

Every container is a CLI entry point; they communicate only through files, so each step can be rerun alone.

```mermaid
flowchart TB
    subgraph EXT[External]
        RAW[("../data/CREMA-D, ../data/RAVDESS<br/>../data/models (YuNet)")]
    end
    subgraph SYS[mffer-exp]
        PREP["<b>Data preparation</b> (env mffer)<br/>python -m mffer.data.cremad<br/>python -m mffer.data.v2 index | splits | features"]
        EXTB["<b>Model B features</b> (env mffer-torch)<br/>scripts/extract_mocanu.py"]
        DS[("<b>Dataset store</b><br/>../data/processed/v2: clips.csv, features.h5,<br/>media.csv, mocanu.h5<br/>+ splits/v2/ (in git)")]
        TRAIN["<b>Centralised trainer</b><br/>python -m mffer.train<br/>(./run t1a | t1b)"]
        FED["<b>Federated simulator</b><br/>python -m mffer.federated<br/>(T3a, T3b)"]
        RUNS[("<b>Run store</b><br/>runs/&lt;config&gt;-s&lt;split&gt;-&lt;stamp&gt;/")]
        REP["<b>Reporting</b><br/>scripts/render_results.py → results.html<br/>python -m mffer.report → ledger, tables"]
    end
    PAPER["../mffer-worldcist27"]

    RAW --> PREP --> DS
    RAW --> EXTB --> DS
    DS --> TRAIN --> RUNS
    DS --> FED --> RUNS
    RUNS --> REP --> PAPER
```

| Container | Technology | Responsibility |
|---|---|---|
| Data preparation | pandas, librosa, OpenCV (YuNet, CLAHE), h5py, multiprocessing | Clip index and labels, frozen splits, model A's features |
| Model B features | PyTorch, torchvision, same `mffer.data.media` | Frozen 3D ResNet-101 and ResNet-18 features, computed once |
| Dataset store | CSV, HDF5 (uint8 faces one clip per chunk; float16 features), JSON | Single source of inputs and splits for every run |
| Centralised trainer | TensorFlow 2.19 / Keras 3 | Train one config on one split; stop on val; test once |
| Federated simulator | Flower 1.43 (Ray backend), same Keras models | FedAvg / FedProx over N clients, server-side val, test once |
| Evaluator (T6) | same Keras models, no training | Scores already-trained runs once on a dataset they never saw (MELD) |
| Run store | files | Everything to trace a number: config, meta, epochs, weights, predictions, test |
| Reporting | pandas, matplotlib, self-contained HTML | Run status, results page, ledger and LaTeX tables |

## Level 3 — Components (inside the `mffer` package)

```mermaid
flowchart LR
    subgraph data[mffer.data]
        CR["cremad<br/>labels"]
        V2["v2<br/>index, splits,<br/>A features"]
        MD["media<br/>speech, faces"]
        SP["splits<br/>actors, clients"]
        PL["pipeline<br/>reader, tf.data"]
    end
    CFG["config"]
    DEV["device"]
    MO["models<br/>A, B, losses"]
    ME["metrics<br/>score, compute"]
    TR["train"]
    FD["federated"]
    RP["report"]

    CR --> V2
    MD --> V2
    SP --> V2
    V2 -.files.-> PL
    SP --> TR & FD
    PL --> TR & FD
    MO --> PL & TR & FD
    ME --> TR & FD & RP
    CFG --> TR & FD & PL & RP
    DEV --> TR & FD
    TR -- "should_stop, score_test,<br/>val_scorer, checkpoints" --> FD
    TR -- PROTOCOL --> RP
```

| Component | Invariant it owns |
|---|---|
| `config` | One place for paths; a run is fully described by its YAML file |
| `data.cremad`, `data.v2` | The definition of every label; one row per usable clip; corpus counts asserted |
| `data.media` | A and B see the same speech interval and faces |
| `data.splits` | No actor in two parts; splits are files, never regenerated; `client_rows` is the single definition of a client's data |
| `data.pipeline` | Feature rows match `clips.csv`; statistics from training rows only; masked labels weigh 0 |
| `models` | Every configuration from one builder; one seed-derivation rule |
| `device` | Metal hidden; device recorded and checked on resume; op determinism on |
| `train` | Same budget and stopping rule for every config; test touched once; exact resume |
| `federated` | Same model, initial weights and stopping rule as `train`; a failed client or a client on another device fails the run |
| `metrics` | Same metric code for every mode; `val_score` defined once |
| `report` | Paper numbers only from counted run directories |

Decision records behind these: [ADR index](adr/README.md).

---

## Function-level tour

### `mffer.train`

Entry point: `python -m mffer.train <config> --split N [--seed S] [--client K]` or `--resume <run-dir>`.

```mermaid
sequenceDiagram
    participant M as main
    participant N as new_run
    participant R as run
    participant K as model.fit
    participant C as callbacks
    M->>M: device.configure()
    M->>N: config + DEFAULTS → runs/<name>-s<split>-<stamp>/ (config.yaml, meta.json)
    M->>R: run(run_dir)
    R->>R: check device, seed, Cremad(dataset), rows, audio_stats, coverage
    R->>R: load_history: resume point? load last-NNN.keras : build_model
    R->>K: fit(train dataset, val dataset, initial_epoch)
    loop every epoch
        K->>C: ValScore → val_score + parts
        K->>C: Reseed (next epoch's dropout)
        K->>C: CSVLogger → epochs.csv row
        K->>C: EpochCheckpoint → best.weights.h5, last-NNN.keras, should_stop
    end
    R->>R: score_test (best weights, once) or score_val (dev configs)
```

| Function | What it does |
|---|---|
| [`DEFAULTS`, `PROTOCOL`](../mffer/train.py#L46) | Protocol 4 values every run inherits: 150 / 20 / 10, monitor `val_score`, batch 16, `dataset: cremad` unless the config says `v2` |
| [`should_stop`](../mffer/train.py#L51) | Budget spent, or at least `min_epochs` done and no improvement for `patience`. Shared with federated rounds |
| [`val_scorer`](../mffer/train.py#L67), [`ValScore`](../mffer/train.py#L77) | Predict the val rows, build a predictions table, `metrics.score` → `val_score` and its four parts into the epoch's logs. First callback, so CSVLogger and EpochCheckpoint see it |
| [`Reseed`](../mffer/train.py#L89) | Dropout state from `(seed, epoch)` at the start of each epoch |
| [`save_atomic`](../mffer/train.py#L101), [`save_checkpoint`](../mffer/train.py#L108) | Write to a temp file then rename; keep only the latest `last-NNN` |
| [`load_history`](../mffer/train.py#L118) | `epochs.csv` cut back to the latest resume point (a crash between row and checkpoint redoes that epoch exactly) |
| [`EpochCheckpoint`](../mffer/train.py#L136) | Best weights on improvement, full model every epoch, sets `stop_training` by `should_stop`; rebuilds its state from `epochs.csv` on resume |
| [`new_run`](../mffer/train.py#L170) | Creates the run directory; writes merged config and meta (git version, versions, machine, device). `--seed ≠ split` and `--client k` change the run name |
| [`corpus_rows`](../mffer/train.py#L58) | T5: with `corpus: {train: X, test: Y}`, keeps train and val rows of corpus X and test rows of corpus Y ([ADR 0027](adr/0027-v2-federated-and-new-kiosk-tests.md)) |
| [`run`](../mffer/train.py#L193) | The whole run (diagram). `local:` configs train on `client_rows(...)[k]` only; `corpus:` configs go through `corpus_rows` |
| [`score_test`](../mffer/train.py#L267) | Loads `best.weights.h5`, predicts test once, writes `predictions.csv`, `test.json` (metrics via `metrics.compute`), inference ms per clip |
| [`score_val`](../mffer/train.py#L245) | For `score_test: false`: `val.json` with the best epoch's validation row |

### `mffer.federated` (T3a, T3b)

Entry point: `python -m mffer.federated <config> --split N` or `--resume`. A config adds
`federated: {clients: N, partition: iid | actor | corpus, mu: <FedProx, optional>}`. One round = one local epoch
on every client; Flower runs clients one at a time in one simulation.

| Function | What it does |
|---|---|
| [`run`](../mffer/federated.py#L242) | Per-client audio statistics (`audio_stats_c<k>.json`), pooled exactly for the server; builds the global model with the same initial weights as `mffer.train`; runs the simulation; test once with the best round |
| [`client_fit`](../mffer/federated.py#L117) | In a worker: the client's rows and statistics, global weights in, dropout and shuffle from `derive_seed(seed, client, round)`, one epoch, weights out with size, metrics and device |
| [`_client_state`](../mffer/federated.py#L81), [`client_model`](../mffer/federated.py#L100) | Per worker: dataset, config, one compiled model per client (loss weights use the client's own coverage), optimiser reset every round |
| [`ProxModel`](../mffer/federated.py#L65) | FedProx: adds (μ/2)‖w − w_global‖² to the training loss only |
| [`make_strategy`](../mffer/federated.py#L202) | FedAvg that fails the run if any client fails or used another device, aggregates in client order (deterministic float sums), and calls `RoundLog` instead of Flower's evaluation |
| [`RoundLog`](../mffer/federated.py#L162) | Server-side counterpart of `EpochCheckpoint`: global model on val, `val_score`, `epochs.csv` row, best and resume weights, `should_stop` |

### `mffer.metrics`

| Function | What it does |
|---|---|
| [`predictions_table`](../mffer/metrics.py#L32) | One row per clip: metadata (incl. `corpus`), and per head `_true`, `_pred`, `_mask`. For a single-task emotion model (B) it adds valence from the predicted emotion and marks `valence_from_emotion` |
| [`score`](../mffer/metrics.py#L58) | Protocol 4's `val_score` and its per-corpus parts (see [protocol.md](protocol.md#the-selection-score)) |
| [`compute`](../mffer/metrics.py#L73) | Test metrics: accuracy and macro-F1 per classification head (overall, by sex, by corpus), MAE per intensity head, `score`, and the IEO intensity-ordering check. A head with no labelled clip in the scored rows reports `{"n": 0}` instead of failing (T5 CREMA-D → RAVDESS, T6 on MELD) |

### `mffer.evaluate` (T6)

Entry point: `python -m mffer.evaluate configs/v2/t6_meld.yaml [--name t6_dry]`. No training, tuning or selection on
the evaluation data ([ADR 0030](adr/0030-t6-zero-shot-on-meld.md)).

| Function | What it does |
|---|---|
| [`select`](../mffer/evaluate.py#L40) | Among the config's `candidates`, those with a counted run on every split; returns the one with the highest mean `val_at_best.val_score` (reads validation only) |
| [`evaluate`](../mffer/evaluate.py#L56) | One source run: its best weights and `audio_stats.json`, predicts every clip of the dataset once, `metrics.compute` plus `valence_vs_sentiment`. Writes `runs/<name>-s<split>-<stamp>/` in the shape of a trained run (`config.yaml` with `source_run`, `evaluation_only: true`; `meta.json` with the selection, costs and `face_share`; `predictions.csv`, `test.json`), so `mffer.report` and `results.html` read it unchanged |
| [`main`](../mffer/evaluate.py#L99) | `select`, then `evaluate` for each of the chosen config's 3 split runs; prints the per-candidate means and the scores |

### `mffer.report`

| Function | What it does |
|---|---|
| [`load_runs`](../mffer/report.py#L82) | One row per run directory with its status (counted / superseded / incomplete / dev / invalid…, see [protocol.md](protocol.md#which-runs-count)) and flattened test metrics. Also used by `scripts/render_results.py` |
| [`results_table`](../mffer/report.py#L177), [`sex_table`](../mffer/report.py#L205), [`ledger`](../mffer/report.py#L218), [`curves_figure`](../mffer/report.py#L240) | Paper outputs in `../mffer-worldcist27` |

**Current limitation:** `EXPERIMENTS` / `TABLES` only know the legacy V1 experiment IDs (B0, U1 … L1). T1 runs
(`t1_a`, `t1_b`) are loaded and get a status, but show as experiment `?` in the ledger and enter no LaTeX table
or figure. Compare T1 in `results.html` (it lists runs by config name) or via `val_at_best.val_score` in each
run's `test.json`.

### `mffer.device`, `mffer.config`, `mffer.baselines`

| Function | What it does |
|---|---|
| [`device.configure`](../mffer/device.py#L23) | Op determinism on; GPU hidden on macOS or with `MFFER_CPU=1`; else memory growth, or a cap with `MFFER_GPU_MB` |
| [`device.check_resume`](../mffer/device.py#L60) | Refuses to resume a run on another device than it started on |
| [`config.load_paths`](../mffer/config.py#L23) | `configs/paths.yaml`, relative to the repository root |
| [`baselines`](../mffer/baselines.py) | B0 majority class / training mean, CREMA-D V1 only (legacy) |
