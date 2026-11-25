# Setup: a new machine, from nothing to a T1 run

> Last verified against the code: `9c193aa`, 25 Nov 2026.

Needs conda, git, git-lfs and ffmpeg, an NVIDIA GPU for reasonable T1 times (CPU works), and about 60 GB of
disk (CREMA-D ~20 GB with features, RAVDESS speech zips ~25 GB, V2 features and `mocanu.h5`).

## 1. Layout on disk

`configs/paths.yaml` resolves everything relative to the repository root:

```
mffer/                       (any parent folder)
├── mffer-exp/               this repository
├── mffer-worldcist27/       the paper (mffer.report writes into it)
└── data/
    ├── CREMA-D/             git clone (raw)
    ├── RAVDESS/
    │   ├── video_speech/    Actor_XX/01-01-*.mp4   (audio-visual speech)
    │   └── audio_speech/    Actor_XX/03-01-*.wav
    ├── models/face_detection_yunet_2023mar.onnx
    └── processed/           clips.csv, cremad.h5 (V1) and v2/ (clips.csv, features.h5, media.csv, mocanu.h5)
```

## 2. Environments

```bash
git clone https://github.com/n0th1ng999/mffer-exp.git
cd mffer-exp
conda env create -f environment.yml      # env "mffer": Python 3.12, TF 2.19 (CUDA on Linux, CPU on macOS), Flower 1.43
python scripts/smoke_test.py             # prints the training device; trains M1/M3 a few steps; 2 Flower rounds
```

Model B's feature extraction needs a second, PyTorch environment, **`mffer-torch`** (the pretrained encoders
are PyTorch-only). *Not recorded in the repository:* there is no environment file for it. It needs PyTorch,
torchvision, opencv, librosa, h5py, pandas, numpy and tqdm (the imports of `scripts/extract_mocanu.py` and
`mffer/data/media.py`).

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

### RAVDESS and the face detector

*Not recorded in the repository as commands:* RAVDESS comes from its Zenodo release (one zip per actor for the
audio-visual speech videos, one zip for audio-only speech; ~25.6 GB for all zips, see
`notebooks/eda_ravdess.ipynb` §1). Unpack into `../data/RAVDESS/video_speech/Actor_XX/` and
`../data/RAVDESS/audio_speech/Actor_XX/`. The YuNet face detector `face_detection_yunet_2023mar.onnx`
(OpenCV Zoo; sha256 starts `8f2383e4`) goes in `../data/models/`.

### V2 index, splits and model A's features

```bash
python -m mffer.data.v2 index              # processed/v2/clips.csv: 7,442 CREMA-D + 1,056 RAVDESS clips (asserted)
python -m mffer.data.v2 splits             # splits/v2/split_{0,1,2}.json (already in git: kept, never overwritten)
python -m mffer.data.v2 features --workers 24   # processed/v2/features.h5 + media.csv
python -m mffer.data.v2 features --limit 50     # optional check file features-50.h5 first
```

### Model B's features

```bash
PYTHONPATH=. <path-to-envs>/mffer-torch/bin/python scripts/extract_mocanu.py [--limit 50]
```

Writes `processed/v2/mocanu.h5` (row order = `v2/clips.csv`). Downloads the encoders on first use:
3D ResNet-101 `r3d101_K_200ep.pth` (Kinetics-700, from github.com/kenshohara/3D-ResNets-PyTorch) and
torchvision's ResNet-18 (ImageNet). See [models.md § model B](models.md#model-b-mocanu-et-al-2023-on-frozen-encoders).

## 4. Check

```bash
python -m pytest -q tests                                   # 57 tests; V2 data tests skip without processed/v2/clips.csv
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
