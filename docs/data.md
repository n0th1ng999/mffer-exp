# Data: from raw clips to training batches

> Last verified against the code: `9c193aa`, 25 Nov 2026. Decision record: [ADR 0024](adr/0024-v2-data-contract.md).

```mermaid
flowchart LR
    CR[("CREMA-D raw<br/>.flv .wav, ratings CSV")] --> IDX1["cremad.build_index"] --> C1[("processed/clips.csv")]
    RV[("RAVDESS raw<br/>.mp4 .wav")] --> IDX2["v2.ravdess_index"]
    C1 --> IDX2b["v2.build_index"]
    IDX2 --> IDX2b --> C2[("processed/v2/clips.csv")]
    S1[("splits/split_i.json<br/>V1 CREMA-D actors")] --> SP["v2.make_splits"]
    C2 --> SP --> S2[("splits/v2/split_i.json")]
    C2 --> MED["media.py<br/>speech interval,<br/>FaceAligner, CLAHE"]
    MED --> FA["v2.write_features"] --> H5A[("v2/features.h5<br/>MFCC + 10 faces")]
    MED --> FB["scripts/extract_mocanu.py<br/>(PyTorch)"] --> H5B[("v2/mocanu.h5<br/>frozen features")]
    C2 & H5A & H5B & S2 --> PL["pipeline.Cremad +<br/>make_dataset"] --> B["batches:<br/>(inputs, targets, weights)"]
```

## Labels (`mffer/data/cremad.py`, `mffer/data/v2.py`)

Both corpora share CREMA-D's label schema, so the pipeline and metrics don't care which corpus a clip is from.

| Column | CREMA-D | RAVDESS |
|---|---|---|
| `displayed_emotion` | ANG DIS FEA HAP NEU SAD (from the filename) | neutral, happy, sad, angry, fearful, disgust → same codes; calm and surprised are dropped |
| `displayed_valence` | HAP positive, NEU neutral, others negative (`cremad.VALENCE`) | same mapping |
| `displayed_intensity` | LO/MD/HI → 1/3, 2/3, 1 on sentence IEO only; else NaN | normal → 2/3, strong → 1; neutral NaN |
| `displayed_level` | LO/MD/HI/XX | RN/RS/XX (kept apart from IEO levels in the metrics) |
| `perceived_emotion` | majority audio-visual vote; 420 ties NaN | NaN (no crowd labels) |
| `perceived_intensity` | mean audio-visual rated intensity / 100 | NaN |
| `age`, `sex` | VideoDemographics.csv | age NaN; sex from actor parity |
| `actor_id` | 1001–1091 | 2000 + k |
| `corpus` | `cremad` | `ravdess` |

NaN labels become sample weight 0 for that head (`pipeline.encode_labels`).

### Functions

| Function | What it does |
|---|---|
| [`cremad.check_version`](../mffer/data/cremad.py#L36) | Asserts the CREMA-D clone is at commit `1658cd3…` (the version every result uses) |
| [`cremad.build_index`](../mffer/data/cremad.py#L42) | One row per usable CREMA-D clip with every label above; [`check`](../mffer/data/cremad.py#L71) asserts counts |
| [`v2.ravdess_index`](../mffer/data/v2.py#L54) | Parses RAVDESS filenames (`01-01-EE-II-SS-RR-AA.mp4`: modality, channel, emotion, intensity, statement, repetition, actor) into the same columns |
| [`v2.build_index`](../mffer/data/v2.py#L73) | Concatenates CREMA-D's `clips.csv` with RAVDESS; [`v2.check`](../mffer/data/v2.py#L86) asserts 7,442 + 1,056 clips, 91 + 24 actors, unique ids |

## Splits (`mffer/data/splits.py`, `mffer/data/v2.py`)

| Function | What it does |
|---|---|
| [`splits.make_split`](../mffer/data/splits.py#L18) | Per sex: permute actors with `seed`, cut 10% val, 20% test, rest train. All parts keep the sex ratio |
| [`v2.make_splits`](../mffer/data/v2.py#L94) | V2 split *i* = V1 split *i* (CREMA-D, read from `splits/split_i.json`) + `make_split(RAVDESS actors, seed=i)`. Never overwrites an existing file |
| [`splits.load_split`](../mffer/data/splits.py#L43) | Reads `splits/v2/` when `dataset="v2"`, else `splits/`; asserts no actor is in two parts |
| [`splits.rows`](../mffer/data/splits.py#L50) | Row indices of `clips.csv` whose actor is in train / val / test |
| [`splits.partition`](../mffer/data/splits.py#L55) | Divides training rows among federated clients: `iid` (shuffled clips round-robin), `actor` (whole actors per client, sex-balanced), `corpus` (one client per corpus, the V2 non-IID case) |
| [`splits.client_rows`](../mffer/data/splits.py#L83) | The one definition of a client's data (`seed` = split id), shared by federated and local-only training |

## Media preprocessing (`mffer/data/media.py`)

Imports only cv2, numpy and librosa, so TensorFlow (model A) and PyTorch (model B) extractors see **the same**
speech interval and the same faces. The preprocessing is part of the model: a kiosk would have to run it too.

| Function | What it does |
|---|---|
| [`load_audio`](../mffer/data/media.py#L30) | 16 kHz mono signal |
| [`speech_interval`](../mffer/data/media.py#L35) | `librosa.effects.trim` at 30 dB below peak → (start s, end s, trimmed). Falls back to the whole clip if the interval is under 0.5 s. RAVDESS is ~half silence, so this matters |
| [`decode`](../mffer/data/media.py#L46) | All frames (BGR) and the frame rate |
| [`frame_picks`](../mffer/data/media.py#L62) | `count` frame indices spread uniformly over the speech interval |
| [`FaceAligner.landmarks`](../mffer/data/media.py#L80) | YuNet detection on a frame downscaled to ≤ 640 px; 5 landmarks of the largest face |
| [`FaceAligner.align`](../mffer/data/media.py#L95) | Similarity transform of the landmarks onto ArcFace's template (scaled 0.85 to keep forehead and chin), or a centre crop when there are none; then CLAHE on the L channel of Lab |
| [`FaceAligner.faces`](../mffer/data/media.py#L111) | For the picked frames: detect, fill missing detections from the nearest detected frame, median-smooth landmarks over 5 frames, align. Returns the faces and the share of frames with a detection |

## Features

### Model A: `processed/v2/features.h5` (`mffer/data/v2.py`)

| Function | What it does |
|---|---|
| [`v2.mfcc`](../mffer/data/v2.py#L122) | 13 MFCCs, n_fft 1024, hop 640 (40 ms), first 100 frames (4 s), zero-padded; returns the real frame count |
| [`v2.extract`](../mffer/data/v2.py#L130) | One clip: speech interval → MFCC of the speech; 10 frames over the speech → aligned faces; media info |
| [`v2.write_features`](../mffer/data/v2.py#L142) | Multiprocess over all clips (one `FaceAligner` per worker). Writes `clip_id`, `audio` (n, 100, 13) float32, `audio_frames`, `video` (n, 10, 224, 224, 3) uint8 chunked per clip; writes to `.partial.h5` and renames at the end. `media.csv`: speech interval, trimmed, face share, fps per clip |

### Model B: `processed/v2/mocanu.h5` (`scripts/extract_mocanu.py`)

Frozen encoders, computed once (PyTorch env `mffer-torch`). Video: 96 aligned faces over the speech = 6 snippets
of 16 → 3D ResNet-101 (Kinetics-700) conv5 → (6, 49, 2048) float16. Audio: spectrogram of the speech cut into 6
one-second windows → ResNet-18 (ImageNet) conv5 averaged over space → (6, 512) float16.

Augmented views for `t1_b_aug` (ADR 0029): `extract_mocanu.py --view k` (k = 1..4) applies model A's flip/crop
rule to the faces (`augment_faces`, seed = (row, k)) before the video encoder and writes the video features to
`mocanu-view<k>.h5`; audio is not augmented. About 24 GPU-minutes and ~10 GB each. Details:
[models.md](models.md#model-b-mocanu-et-al-2023-on-frozen-encoders).

### T6 data: MELD test split (`mffer/data/meld.py`)

Evaluation only ([ADR 0030](adr/0030-t6-zero-shot-on-meld.md)): MELD (Poria et al. 2019, TV dialogue from
*Friends*, GPL-3.0), `test_sent_emo.csv` and its videos only, never the train or dev splits. Everything goes to
`processed/meld/`, read by `Cremad(dataset="meld")`.

```bash
python -m mffer.data.meld wavs        # first: 16 kHz mono wavs from the mp4s (ffmpeg)
python -m mffer.data.meld index       # clips.csv (V2 label schema) + skipped.csv; asserts the wavs exist
python -m mffer.data.meld features    # features.h5 + media.csv, the same T0 contract (v2.write_features)
```

| Function | What it does |
|---|---|
| [`labels_to_clips`](../mffer/data/meld.py#L53) | MELD rows → the V2 columns: emotion map (surprise → NaN, masked), valence from the emotion, MELD's `sentiment` kept as its own column; sex for the six main characters (others "Unknown"); actor id 3000 + speaker index; no intensity, perceived labels or age |
| [`build_index`](../mffer/data/meld.py#L77) | Needs the wavs (asserted). Probes every mp4 (`_probe`); a clip whose video or wav is missing or decodes to no frames goes to `skipped.csv` and is left out, never zero-filled |
| [`write_wavs`](../mffer/data/meld.py#L99) | ffmpeg → 16 kHz mono wavs in `MELD/wav_test/` (librosa can't read the mp4s here) |

## Input pipeline (`mffer/data/pipeline.py`)

The only code that reads features during training; shared by the centralised trainer, federated clients and
the baselines. It guarantees:

1. `clips.csv` row *i* is row *i* of every feature file (`clip_id` compared on open).
2. Normalisation statistics come only from the rows the model trains on (per client in FL).
3. A missing label has sample weight 0, so it adds nothing to a loss or a metric.
4. The same rows, seed and statistics give the same batches; evaluation keeps row order, so prediction *i*
   belongs to row *i*.

| Function | What it does |
|---|---|
| [`Cremad`](../mffer/data/pipeline.py#L51) | Despite the name, the reader for either dataset: `Cremad(dataset="v2")` opens `processed/v2/clips.csv` + `features.h5` (`DATASETS`). Holds encoded targets and weights for every clip; MFCC audio in memory; video and `mocanu.h5` read on demand |
| [`Cremad.read`](../mffer/data/pipeline.py#L86) | Audio (+ video) for given rows. Video is read one clip (one HDF5 chunk) at a time: multi-row selection was ~80× slower |
| [`Cremad.read_mocanu`](../mffer/data/pipeline.py#L95) | Model B's features for given rows, float16 → float32. With `views` (training with augmentation only), row *i* takes its video features from `mocanu-view<k>.h5` (0 = clean `mocanu.h5`) |
| [`encode_labels`](../mffer/data/pipeline.py#L109) | One-hot / scalar targets and 0/1 weights per head; `emotion_embedding` (model B's metric loss) reuses the emotion labels |
| [`label_coverage`](../mffer/data/pipeline.py#L132) | Share of rows with a label, per head; divides the loss weights ([ADR 0006](adr/0006-masked-heads-coverage.md)) |
| [`AudioStats`](../mffer/data/pipeline.py#L138), [`fit_stats`](../mffer/data/pipeline.py#L168) | Per-coefficient mean/std over real (non-padded) frames, in float64; saved as `audio_stats.json`. `AudioStats.combine` pools client statistics exactly (FL) |
| [`_inputs`](../mffer/data/pipeline.py#L175) | Builds a batch's inputs: model B → its frozen features; model A → normalised audio with padded frames set back to exactly 0, uint8 video, optional text one-hot and demographics |
| [`make_dataset`](../mffer/data/pipeline.py#L230) | `tf.data` of `(inputs, targets, sample_weights)`. Training: rows reshuffled every epoch with `derive_seed(seed, epoch)` (a resumed run passes `first_epoch` and shuffles as if uninterrupted). Evaluation: row order. Video cast to float /255 in a parallel `map`; `prefetch(2)` overlaps reading with the GPU step |
| [`augment`](../mffer/data/pipeline.py#L195), [`valence_class_weights`](../mffer/data/pipeline.py#L161) | Optional training-only options. `augment`: model A's flip/crop on the pixels (`t1_a_aug`); for model B, `make_dataset` instead draws one of `MOCANU_VIEWS + 1` stored views per clip from `derive_seed(seed, epoch, 1)` (`t1_b_aug`, ADR 0029). Validation and test are always clean |

### One element

| Key | Shape, dtype | Model |
|---|---|---|
| `audio` | (100, 13) float32, normalised, padding 0 | A |
| `video` | (10, 224, 224, 3) float32 in [0, 1] | A |
| `mocanu_video`, `mocanu_audio` | (6, 49, 2048), (6, 512) float32 | B |
| targets | one per head in `spec.heads`; masked targets are zeros | both |
| sample weights | 0/1 per head | both |
