# Setup: a new machine, from nothing to a T1 run

> Last verified against the code: `e33d870` + fetch_data.py, environment-torch.yml, 25 Nov 2026.

Needs conda, git, git-lfs and ffmpeg, an NVIDIA GPU for reasonable T1 times (CPU works), and about 60 GB of
disk (CREMA-D ~20 GB with features, RAVDESS speech zips 13.6 GB plus ~7 GB unpacked, V2 features and `mocanu.h5`; MELD 10.9 GB archive plus its test split, for T6).

## 1. Layout on disk

`configs/paths.yaml` resolves everything relative to the repository root:

```
mffer/                       (any parent folder)
├── mffer-exp/               this repository
├── mffer-worldcist27/       the paper (mffer.report writes into it)
└── data/
    ├── CREMA-D/             git clone (raw)
    ├── RAVDESS/             raw/ (25 zips) + unpacked:
    │   ├── video_speech/    Actor_XX/01-01-*.mp4   (audio-visual speech)
    │   └── audio_speech/    Actor_XX/03-01-*.wav
    ├── models/              face_detection_yunet_2023mar.onnx, r3d101_K_200ep.pth
    └── processed/           clips.csv, cremad.h5 (V1) and v2/ (clips.csv, features.h5, media.csv, mocanu.h5)
```

## 2. Environments

```bash
git clone https://github.com/n0th1ng999/mffer-exp.git
cd mffer-exp
conda env create -f environment.yml      # env "mffer": Python 3.12, TF 2.19 (CUDA on Linux, CPU on macOS), Flower 1.43
python scripts/smoke_test.py             # prints the training device; trains M1/M3 a few steps; 2 Flower rounds
```

Model B's feature extraction needs a second, PyTorch environment, **`mffer-torch`**, because the pretrained
encoders are PyTorch-only:

```bash
conda env create -f environment-torch.yml   # env "mffer-torch": Python 3.11, torch 2.15.0, torchvision 0.29.2, ...
```

Its versions are pinned to the env that produced `mocanu.h5`; another torch/torchvision can change the frozen
features slightly, and with them model B's results.

### Linux or Windows (WSL2) with an NVIDIA GPU

On Windows everything runs inside WSL2 (Ubuntu), never in PowerShell.

```bash
# Windows only, admin PowerShell, then reboot and open "Ubuntu"
wsl --install -d Ubuntu
wsl --update          # an old WSL (e.g. 2.0.x) fails to start Ubuntu with Wsl/Service/E_UNEXPECTED
```

1. **Driver:** the normal Windows (or Linux) NVIDIA driver. Inside WSL2 install **no** driver and no CUDA
   toolkit: `tensorflow[and-cuda]` brings its own CUDA libraries. `nvidia-smi` inside Ubuntu must list the card.
2. **Tools:** `sudo apt install -y git git-lfs ffmpeg`; Miniforge for conda; `pipx install pre-commit`.
3. **Memory:** WSL2 gets half the RAM by default; give it more in `%UserProfile%\.wslconfig`
   (`[wsl2]`, `memory=26GB`, `processors=32`), then `wsl --shutdown`.
4. **Data in the Linux home** (`~/mffer/...`), not `/mnt/c/...`: reading HDF5 across the boundary is many
   times slower.
5. **Check:** `python scripts/smoke_test.py` must print `training device: cuda ['NVIDIA GeForce RTX ...']`.

Two runs in parallel on one GPU: set `MFFER_GPU_MB=<n>` per process (`mffer/device.py`). Without it, two
processes with memory growth fill the card and spill into shared memory under WSL2 (~8x slower, 25 Nov).

## 3. Data

### CREMA-D (also the base of V2)

```bash
cd ../data
git lfs install
git clone https://github.com/CheyneyComputerScience/CREMA-D.git
git -C CREMA-D checkout 1658cd342dff90010aa843eaeebd53610a08b1dc   # the version every result uses
cd ../mffer-exp
python -m mffer.data.cremad --summary    # checks the commit, writes ../data/processed/clips.csv
```

`processed/clips.csv` (CREMA-D) is required: `mffer.data.v2 index` starts from it. The V1 feature file
`cremad.h5` (`python -m mffer.data.features`) is **not** needed for V2 runs.

### RAVDESS, MELD and the pretrained models

```bash
python scripts/fetch_data.py           # downloads what is missing, verifies every hash, unpacks RAVDESS and MELD test
python scripts/fetch_data.py --check   # verify only, no network (~20 s)
```

Every file is pinned by the hash recorded when V2 was set up, so a changed or wrong file fails instead of
silently changing results:

| Input | Source | Pinned by |
|---|---|---|
| RAVDESS: the 25 speech zips V2 uses (24 audio-video actors + audio speech, 13.6 GB) → `RAVDESS/raw/` | Zenodo record 1188976 (Livingstone & Russo 2018), **CC BY-NC-SA 4.0, non-commercial** | Zenodo's MD5 per zip |
| Unpacked `RAVDESS/video_speech/Actor_XX/01-01-*.mp4` (audio-video only; the zips' video-only copies are skipped) and `audio_speech/Actor_XX/03-01-*.wav` | the zips above | 24 actors × 60 files each, checked |
| MELD: `MELD.Raw.tar.gz` → `MELD/raw/`, test split unpacked to `MELD/` (T6 only) | Hugging Face `declare-lab/MELD` (Poria et al. 2019), **GPL-3.0** | sha256 `a56b4407…`, 10,878,146,150 bytes |
| `models/face_detection_yunet_2023mar.onnx` (face detector, `mffer.data.media`) | OpenCV Zoo, downloaded by the script | sha256 `8f2383e4…`, 232,589 bytes |
| `models/r3d101_K_200ep.pth` (model B's video encoder) | **manual**: the "Pre-trained models" Google Drive folder in the README of [3D-ResNets-PyTorch](https://github.com/kenshohara/3D-ResNets-PyTorch) (Drive has no stable direct link; the script prints it) | sha256 `328230bb…`, 694,002,287 bytes |

ResNet-18 (model B's audio encoder) is torchvision's `IMAGENET1K_V1`, downloaded and hash-checked by
torchvision on first use.

### V2 index, splits and model A's features

```bash
python -m mffer.data.v2 index              # processed/v2/clips.csv: 7,442 CREMA-D + 1,056 RAVDESS clips (asserted)
python -m mffer.data.v2 splits             # splits/v2/split_{0,1,2}.json (already in git: kept, never overwritten)
python -m mffer.data.v2 features --workers 24   # processed/v2/features.h5 + media.csv
python -m mffer.data.v2 features --limit 50     # optional check file features-50.h5 first
```

### Model B's features

```bash
conda run -n mffer-torch python scripts/extract_mocanu.py [--limit 50]
for k in 1 2 3 4; do conda run -n mffer-torch python scripts/extract_mocanu.py --view $k; done   # only for t1_b_aug
```

Writes `processed/v2/mocanu.h5` (row order = `v2/clips.csv`). Needs `models/r3d101_K_200ep.pth` from
`fetch_data.py`'s step above; ResNet-18 is fetched by torchvision. See
[models.md § model B](models.md#model-b-mocanu-et-al-2023-on-frozen-encoders).

### MELD (T6 only)

T6 needs MELD's test split ([ADR 0030](adr/0030-t6-zero-shot-on-meld.md)). `python scripts/fetch_data.py` (above)
fetches it with everything else: `MELD.Raw.tar.gz` (10.9 GB) from the authors' lab on Hugging Face (declare-lab/MELD;
the University of Michigan server refuses connections from here), verified by sha256, kept in `../data/MELD/raw/`.
Only the test split is unpacked: `MELD/test_sent_emo.csv` (2,610 utterances) and
`MELD/output_repeated_splits_test/*.mp4` (2,615 mp4s; 5 have no label row and are not indexed). Then build the T6
inputs, **in this order** (`index` checks every wav, so `wavs` comes first):

```bash
python -m mffer.data.meld wavs        # 16 kHz mono wavs from the mp4s (ffmpeg)
python -m mffer.data.meld index       # processed/meld/clips.csv + skipped.csv
python -m mffer.data.meld features    # processed/meld/features.h5 + media.csv
```

## 4. Check

```bash
python -m pytest -q tests                                   # 61 tests; V2 data tests skip without processed/v2/clips.csv
python -m mffer.train configs/v2/smoke_a.yaml --split 0     # 2 epochs, val only: A runs end to end on V2
python -m mffer.train configs/v2/smoke_b.yaml --split 0     # 3 epochs, val only: B runs end to end
```

## What reproduces and what doesn't

- Labels, masks, splits, features and seeds are identical on every machine. The splits are versioned files,
  never regenerated.
- Training is deterministic ([ADR 0016](adr/0016-deterministic-ops.md)): the same commit, data, seed, device and
  package versions reproduce a run **bit for bit**, also after an interrupted run is resumed, and for federated
  runs.
- Across devices (CPU vs CUDA) or TensorFlow versions, float rounding differs and grows to a few tenths of a
  point per run: compare against the mean ± sd over the three splits, not single runs. The Metal GPU on macOS is
  always hidden (it diverges, [ADR 0015](adr/0015-cuda-allowed-metal-not.md)); `MFFER_CPU=1` forces the CPU.
- Each run's `meta.json` records git version, TensorFlow/Keras versions, machine, device and GPU model. The
  exact Mac package versions of the earlier runs are in `requirements-macos-arm64.lock`.
