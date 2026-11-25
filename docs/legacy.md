# Legacy (V1) code still in the repository

> Last verified against the code: `9c193aa`, 25 Nov 2026.

**Don't run this for the paper.** V1 trained on CREMA-D alone, with whole-clip audio and centre-cropped
frames, under protocols 1–3 (V1 monitor: validation valence macro-F1). It was replaced by V2 (CREMA-D + RAVDESS,
[ADR 0024](adr/0024-v2-data-contract.md)) and protocol 4 ([ADR 0026](adr/0026-protocol-4-selection-score.md)).
V1 runs are archived in `runs/_archive/v1-20261125/` (its `README.md` and `MANIFEST.csv` list them).

The code is kept because parts of it are reused, and because the federated configs are templates for the next
phase. It still runs, so it is guarded.

## How it is guarded

- `./run b0|u1|u2|c1|c2|d1|d2|d3|d4|f1|f2|f3|f4|l1` and `./run dev …` print a legacy warning and wait for `y`
  before starting (`MFFER_LEGACY=1` skips the question, for scripts).
- A legacy config without `dataset: v2` trains on V1 data (`dataset: cremad`, the default in `train.DEFAULTS`).
  Its runs still get protocol 4 now, but they are CREMA-D only and no V2 decision uses them.
- `python -m mffer.train configs/runs/<x>.yaml` directly is **not** guarded: use `./run`.

## What is legacy, and what is not

| Item | Status | Notes |
|---|---|---|
| `configs/runs/*.yaml` (u1, u2, c1, c2, d1–d4, f1–f4, l1) | legacy | V1 experiments on CREMA-D. `f*_*.yaml` and `l1_local.yaml` show the `federated:` / `local:` config sections the next phase will reuse with `dataset: v2` |
| `configs/dev/*.yaml`, `scripts/dev_summary.py`, `./run dev` | legacy | V1 dev sweep (ADR 0017) of the optional encoder flags (ADRs 0018–0022), never completed; the flags stay off |
| `mffer/baselines.py` (B0), `./run b0` | legacy | Majority-class baseline, reads `processed/clips.csv` (CREMA-D only) |
| `mffer/data/features.py` → `cremad.h5`, `logmel.h5` | legacy | V1 features (whole clip, centre crop). V2 uses `mffer.data.v2` → `features.h5` |
| Presets `m1`, `d1`, `d3`, `d4`, `m3`, `audio_only`, `video_only` | legacy | The V1 design ladder. `d2` is current (model A) |
| `mffer.report` `EXPERIMENTS` / `TABLES` | legacy content in current code | Paper tables still list the V1 experiment IDs; T1 isn't in them yet |
| `scripts/lab_stability.py`, `scripts/timing_pilot.py`, `scripts/smoke_test.py` | current tools on V1 data | Device and timing checks; they read V1 `cremad.h5` (smoke test uses random tensors) |
| `mffer/data/cremad.py`, `processed/clips.csv` | **current** | V2's index starts from it |
| `splits/split_{0,1,2}.json` | **current** | V2 split *i* = these CREMA-D actors + RAVDESS |
| `mffer/federated.py` | **current** (next phase) | Supports `dataset: v2` and the `corpus` partition |

## V1 experiment IDs (for reading old runs and ADRs)

| ID | Config | Meaning |
|---|---|---|
| B0 | `b0_majority` | majority class / training mean |
| U1, U2 | `u1_audio`, `u2_video` | audio-only, video-only |
| C1, C2 | `c1_m1`, `c2_m3` | M1 (simple audio-visual), M3 (full: deep visual, gates, text, demographics) |
| D1–D4 | `d1` … `d4` | design ladder from M1 to M3, one change per step |
| F1, F2, F3, F4 | `f1_iid`, `f2_actor`, `f3_actor4`, `f4_fedprox` | FL-IID, FL by actor (2 and 4 clients), FedProx μ 0.01 |
| L1 | `l1_local` (`--client k`) | each F2 client alone |
