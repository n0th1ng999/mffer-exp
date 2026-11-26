# Architecture Decision Records

One file per decision that shapes the experiments or the code, in Michael Nygard's format: **Context**
(the forces at play), **Decision**, **Consequences** (what becomes easier, harder, or must be reported).
They answer "why is it done this way?" for reviewers, co-authors and the paper's Methods section.

Rules:
- A record is never edited to change its decision. A new record supersedes it, and the old one's status
  becomes `Superseded by NNNN`.
- Any change to the architecture or the experimental protocol adds or supersedes a record in the same commit.
- Copy `template.md` for a new record; number sequentially.

| # | Decision | Status |
|---|---|---|
| [0001](0001-cpu-only-training.md) | Train on the CPU only; GPU runs are invalid | Accepted, 18 Nov 2026; CPU-only superseded by 0015 |
| [0002](0002-frozen-actor-splits.md) | Three frozen actor-grouped, sex-stratified splits; seed = split id | Accepted, 18 Nov 2026 |
| [0003](0003-test-once-val-selected.md) | Early stopping on val; test scored once with the best weights | Accepted, 18 Nov 2026; metric superseded by 0014 |
| [0004](0004-training-budget-90.md) | Budget of 90 epochs (or rounds), patience 5, for every configuration | Accepted, 18 Nov 2026; metric superseded by 0014 (then 0026); patience and budget amended by 0023. V1 history |
| [0005](0005-one-model-builder.md) | One model builder; every configuration is a preset of flags | Accepted, 18 Nov 2026 |
| [0006](0006-masked-heads-coverage.md) | Missing labels masked per head; loss weight divided by label coverage | Accepted, 18 Nov 2026 |
| [0007](0007-fl-round-protocol.md) | FL: one local epoch per round, fresh Adam per round, server-side val | Accepted, 19 Nov 2026 |
| [0008](0008-per-client-normalisation.md) | FL: audio normalisation per client, pooled exactly on the server | Accepted, 19 Nov 2026 |
| [0009](0009-fail-whole-round.md) | FL: a client failure or a visible GPU fails the run | Accepted, 19 Nov 2026 |
| [0010](0010-local-only-same-rows.md) | L1 trains on exactly F2's client rows; reported as the mean of clients | Accepted, 19 Nov 2026; V1 experiment (L1), `client_rows` rule still in code |
| [0011](0011-generated-paper-numbers.md) | Paper numbers come only from counted run directories | Accepted, 19 Nov 2026 |
| [0012](0012-fedprox-untuned-mu.md) | FedProx with μ = 0.01, not tuned | Accepted, 19 Nov 2026; V1 experiment (F4), `ProxModel` kept for the FL phase |
| [0013](0013-lint-no-formatter.md) | Lint with ruff, no auto-formatter; hooks outside the experiment env | Accepted, 19 Nov 2026 |
| [0014](0014-primary-metric-valence-f1.md) | Primary metric valence macro-F1, then displayed and perceived intensity MAE; it picks the epoch | Accepted, 19 Nov 2026; selection superseded by 0026 |
| [0015](0015-cuda-allowed-metal-not.md) | Train on CUDA where available; Metal stays hidden; device recorded and checked | Accepted, 19 Nov 2026; CUDA checked 20 Nov; non-determinism superseded by 0016 |
| [0016](0016-deterministic-ops.md) | Every run is deterministic: op determinism, explicit dropout seeds, exact resume, ordered FedAvg | Accepted, 20 Nov 2026 |
| [0017](0017-protocol-2-dev-runs.md) | Protocol 2: versioned runs; model changes chosen on validation-only dev runs | Accepted, 24 Nov 2026; versioning in force (now protocol 4); the dev sweep was not completed (legacy) |
| [0018](0018-masked-audio-pooling.md) | Pool audio over real frames only | Proposed, 24 Nov 2026; not adopted: flag off in V2 / T1 |
| [0019](0019-balanced-valence-loss.md) | Inverse-frequency valence loss weights, training only | Proposed, 24 Nov 2026; not adopted: flag off in V2 / T1 |
| [0020](0020-logmel-audio.md) | Log-mel audio features with a 2-D conv encoder | Proposed, 24 Nov 2026; not adopted: flag off in V2 / T1 |
| [0021](0021-deterministic-augmentation.md) | Deterministic training-time augmentation | Proposed, 24 Nov 2026; tested in V2 by `t1_a_aug` (ADR 0028) |
| [0022](0022-model-capacity.md) | Model capacity (width, visual blocks) chosen on validation | Proposed, 24 Nov 2026; not adopted: flag off in V2 / T1 |
| [0023](0023-minimum-epochs-before-early-stop.md) | Protocol 3: no early stop before 20 epochs (or rounds), patience 10, budget 150 | Accepted, 24 Nov 2026; stopping rule in force, monitor replaced by 0026 |
| [0024](0024-v2-data-contract.md) | V2 data contract: CREMA-D + RAVDESS, aligned faces, audio and frames inside the speech | Accepted, 25 Nov 2026 |
| [0025](0025-model-b-mocanu-frozen.md) | Model B: Mocanu et al. (2023) on frozen pretrained encoders | Accepted, 25 Nov 2026 |
| [0026](0026-protocol-4-selection-score.md) | Protocol 4: select on the mean of valence and emotion macro-F1 per corpus | Accepted, 25 Nov 2026; winner rule amended by 0028 |
| [0027](0027-v2-federated-and-new-kiosk-tests.md) | V2 tests after T1: FedAvg per corpus (T3a), random actor clients (T3b), new kiosk (T5) | Accepted, 25 Nov 2026 |
| [0028](0028-t1-winner-model-a.md) | T1 winner: model A, chosen for size and inference time over B's validation lead | Accepted, 26 Nov 2026 |
| [0029](0029-augmentation-as-a-t1-variant-of-both-models.md) | Augmentation is a variant of both T1 models (T1.1 A, T1.2 B), with stored views for B | Accepted, 26 Nov 2026 |
| [0030](0030-t6-zero-shot-on-meld.md) | T6: the best federated model, zero-shot on MELD (test only) | Accepted, 26 Nov 2026 |
