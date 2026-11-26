# Models: how `mffer/models.py` builds A and B

> Last verified against the code: `9c193aa`, 25 Nov 2026. Decision records: [ADR 0005](adr/0005-one-model-builder.md)
> (one builder), [ADR 0025](adr/0025-model-b-mocanu-frozen.md) (model B).

Every model comes from [`build_model(spec, coverage)`](../mffer/models.py#L294). A run config names a preset and
may override any field (`model: {preset: d2, width: 2}`); [`spec_from_config`](../mffer/models.py#L396) turns
it into a frozen `ModelSpec`. Two configurations differ only by the fields they declare.

## `ModelSpec` and presets

[`ModelSpec`](../mffer/models.py#L42) fields: `arch` (`mffer` = model A family, `mocanu` = model B), `audio`,
`video`, `visual` (`simple` | `deep`), `gating`, `text`, `demographics`, the optional encoder flags
`audio_pool`, `audio_features`, `balance_valence`, `augment`, `width`, `visual_blocks`, and `loss_weights` (its
keys are the model's heads).

| Preset | Used by | Spec |
|---|---|---|
| **`d2`** | **Model A, the T1 winner** (`t1_a`; `t1_a_aug` with `augment: true`; T3a/T3b/T5; `smoke_a`) | audio (MFCC) + deep visual encoder + modality gates; 5 heads |
| **`mocanu`** | **Model B**, T1 only (`t1_b`; `t1_b_aug` with `augment: true`; `smoke_b`; not run federated, ADR 0028) | `arch="mocanu"`; heads `displayed_emotion` + `emotion_embedding` |
| `m1`, `d1`, `d3`, `d4`, `m3`, `audio_only`, `video_only` | legacy V1 configs only | the V1 design ladder ([legacy.md](legacy.md)) |

The optional encoder flags (masked pooling, balanced valence, log-mel, augmentation, width, visual blocks;
ADRs 0018–0022) are **off** in both presets. Only `augment` is used, by `t1_a_aug` and `t1_b_aug`: for A it
changes the pixels on the fly, for B it picks one of 5 stored feature views per clip and epoch
([ADR 0029](adr/0029-augmentation-as-a-t1-variant-of-both-models.md); [data.md](data.md#model-b-processedv2mocanuh5-scriptsextract_mocanupy)).

## Model A (preset `d2`)

```mermaid
flowchart TB
    A["audio (100, 13)<br/>normalised MFCC"] --> AE["Conv1D 64, k5, ReLU → BN<br/>→ global average pool → Dense 64"]
    V["video (10, 224, 224, 3)"] --> VE["per frame: 3 × [Conv2D 32/64/128 + BN + MaxPool 2]<br/>→ global average pool<br/>→ BiLSTM 64 over 10 frames → Dense 128"]
    AE --> GA["Gate: × sigmoid(Dense 1)"]
    VE --> GV["Gate: × sigmoid(Dense 1)"]
    GA & GV --> C["Concatenate (192)"]
    C --> T["Dense 256 + Dropout 0.4 → Dense 128"]
    T --> H1["displayed_emotion (6, softmax)"]
    T --> H2["perceived_emotion (6, softmax)"]
    T --> H3["displayed_valence (3, softmax)"]
    T --> H4["displayed_intensity (1, sigmoid, MSE)"]
    T --> H5["perceived_intensity (1, sigmoid, MSE)"]
```

About 0.30 M parameters. On V2, the perceived heads learn from CREMA-D clips only (masked on RAVDESS).

| Function / layer | What it does |
|---|---|
| [`audio_encoder`](../mffer/models.py#L143) | Conv1D(64, 5) + BatchNorm → mean over time → Dense 64. Variants: masked mean over real frames (`audio_pool="masked"`), log-mel 2-D encoder ([`logmel_encoder`](../mffer/models.py#L156)) |
| [`visual_encoder`](../mffer/models.py#L172) | `deep`: per frame (TimeDistributed) 3 conv blocks, the first with stride 2 → global average pool → BiLSTM(64) → Dense 128. `simple` (M1, legacy): one Conv2D + LSTM(32) |
| [`Gate`](../mffer/models.py#L87) | Multiplies an encoding by a learned scalar in (0, 1) computed from it, so the model can down-weight a modality per clip |
| [`build_model`](../mffer/models.py#L294) | Inputs per flag → encoders → gates → fusion (concatenation for audio+video; hierarchical two-group fusion once text or demographics are on) → shared trunk Dense 256 + Dropout 0.4 → Dense 128 → one Dense head per `spec.heads` |

## Model B (Mocanu et al. 2023 on frozen encoders)

Mocanu, Tapu & Zaharia, *Image and Vision Computing* 133:104676 (2023). The pretrained encoders run once,
offline (`scripts/extract_mocanu.py`); only the attention, fusion and classifier are trained here (~12.9 M
parameters). It is single-task: valence is read off the predicted emotion when scoring.

```mermaid
flowchart TB
    FV["mocanu_video (6, 49, 2048)<br/>3D ResNet-101 conv5, frozen<br/>6 snippets × 7×7 positions"] --> P["Dense 1024 (projection)"]
    P --> VS["spatial MHSA, 8 heads<br/>over the 49 positions of each snippet"]
    VS --> VC["channel MHSA<br/>over the 1024 channels (tokens of 49)"]
    VC --> M["mean over positions → (6, 1024)"]
    M --> VT["temporal MHSA over 6 snippets → 512"]
    FA["mocanu_audio (6, 512)<br/>ResNet-18 conv5 on spectrogram windows, frozen"] --> AT["temporal MHSA over 6 windows → 512"]
    VT & AT --> X["CrossModalFusion<br/>Corr = A W Vᵀ; softmax-weighted cross terms;<br/>[tanh(V + W_v V), tanh(A + W_a A)] → (6, 1024)"]
    X --> F["Flatten → Dropout 0.3 → FC 256 ReLU"]
    F --> E["displayed_emotion (6, softmax)<br/>cross-entropy"]
    F --> L["emotion_embedding: L2-normalised 256<br/>EmotionMetricLoss"]
```

| Function / layer | What it does |
|---|---|
| [`build_mocanu`](../mffer/models.py#L271) | The graph above; `heads=8` for every multi-head self-attention |
| [`CrossModalFusion`](../mffer/models.py#L199) | Paper Eq. 7–11: correlation `Corr = D_A W D_Vᵀ` (W Xavier-initialised), column-wise softmax weights per modality, tanh skip connection, concatenated |
| [`EmotionMetricLoss`](../mffer/models.py#L230) | Paper Eq. 14–16: triplet loss on squared distances of L2-normalised embeddings over all valid triplets in the batch. Negatives are split by polarity (`POLARITY`: negative ANG DIS FEA SAD, positive HAP, neutral NEU, i.e. our valence classes): a positive must be closer than a *related* emotion (same polarity, margin α = 0.2), which must be closer than another polarity (margin β = 0.2). Anchors without a related emotion in the batch (HAP, NEU) use the plain triplet term |
| [`L2Normalize`](../mffer/models.py#L218), [`MeanLastAxis`](../mffer/models.py#L224) | Small helper layers |

The paper leaves several choices open (conv5 size, window placement, channel-attention dimensions, loss
margins and mining…); each choice made here is listed in ADR 0025's table.

## Compilation, optimiser, seeds

| Function | What it does |
|---|---|
| [`applied_loss_weights`](../mffer/models.py#L344), [`compile_model`](../mffer/models.py#L352) | Adam(1e-4); loss per head (`categorical_crossentropy`, `mse` or `EmotionMetricLoss`); loss weight = configured weight ÷ label coverage (0 for a head with no label in the training rows); weighted metrics (accuracy and macro-F1 per classification head, MAE per intensity head), so masked clips don't count |
| [`reset_optimizer`](../mffer/models.py#L368) | Zeroes Adam's step and moments without recompiling (federated clients; recompiling leaked ~70 MB per round) |
| [`derive_seed`](../mffer/models.py#L380) | The one rule for derived seeds: `SeedSequence(parts)` → 32-bit seed (shuffle per epoch, dropout per epoch, client per round) |
| [`reseed`](../mffer/models.py#L385) | Sets every dropout layer's generator state from a seed, so a resumed run, or a client in a fresh worker process, gets the same masks as an uninterrupted run |

Custom layers are registered with `keras.saving.register_keras_serializable`, so `last-NNN.keras`
checkpoints load without extra code.
