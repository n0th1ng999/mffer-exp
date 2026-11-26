"""Download and verify the external inputs of V2 that are not in git: RAVDESS, MELD's test split and the pretrained
models.

    python scripts/fetch_data.py                 # download what is missing, verify everything, unpack RAVDESS
    python scripts/fetch_data.py --check         # verify only (no network): hashes, then unpacked clip counts

Everything goes under the data directory (the parent of `raw` in configs/paths.yaml, normally ../data). Every file
is pinned by a hash recorded when the V2 experiments were set up (25 Nov 2026), so a changed or wrong file fails
loudly instead of silently changing the results. Standard library only: runs in `mffer` or `mffer-torch`.

RAVDESS (ADR 0024): Livingstone & Russo (2018), Zenodo record 1188976 (doi 10.5281/zenodo.1188976), licence
CC BY-NC-SA 4.0 (non-commercial). Only the 25 speech zips V2 uses are fetched (24 audio-video actors + the audio
speech zip; 13.6 GB), out of 49. Each zip is checked against Zenodo's MD5 and kept in RAVDESS/raw/. Unpacked:
- RAVDESS/video_speech/Actor_XX/01-01-*.mp4: the audio-video files only (modality 01; the zips also hold
  video-only copies, modality 02, which V2 does not use), 60 per actor, 1,440 in total;
- RAVDESS/audio_speech/Actor_XX/03-01-*.wav: 60 per actor, 1,440 in total.

MELD (T6, ADR 0030): Poria et al. (2019), licence GPL-3.0. `MELD.Raw.tar.gz` (10.9 GB) is the authors' own copy on
Hugging Face (declare-lab/MELD; the university server refused connections), pinned by SHA-256 and kept in MELD/raw/.
Only the test split is unpacked: MELD/test_sent_emo.csv (2,610 utterances) and
MELD/output_repeated_splits_test/dia<D>_utt<U>.mp4 (macOS "._" resource files skipped). Then
`python -m mffer.data.meld wavs | index | features`.

Models (models/):
- face_detection_yunet_2023mar.onnx: YuNet face detector, OpenCV Zoo (MIT), used by mffer.data.media.
- r3d101_K_200ep.pth: 3D ResNet-101 on Kinetics-700 (Hara et al. 2018, github.com/kenshohara/3D-ResNets-PyTorch,
  MIT), model B's video encoder. Hosted only in a Google Drive folder, which has no stable direct link: this script
  prints where to get it and verifies it. ResNet-18 (ImageNet) is downloaded and hash-checked by torchvision itself.
"""
import argparse
import hashlib
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mffer.config import load_paths  # noqa: E402

ZENODO = "https://zenodo.org/api/records/1188976/files/{name}/content"
RAVDESS_ZIPS = {  # name: (md5, bytes), from Zenodo's record 1188976
    "Audio_Speech_Actors_01-24.zip": ("bc696df654c87fed845eb13823edef8a", 208468073),
    "Video_Speech_Actor_01.zip": ("3c8ececaf392b4a9b11b32271f4f6d01", 552968353),
    "Video_Speech_Actor_02.zip": ("a6f40d413b2e6ef25b3a595099e59abb", 570673024),
    "Video_Speech_Actor_03.zip": ("68fa240ddd8a3cc410c64efe5fb2b0e4", 567824665),
    "Video_Speech_Actor_04.zip": ("013eed832af1f7e97082aae398a00dbe", 546560009),
    "Video_Speech_Actor_05.zip": ("b00e17d61374ef6ba86fef35d50a20fb", 562966425),
    "Video_Speech_Actor_06.zip": ("3c42877921cc08cfb5c841a0f2cb94a7", 568517859),
    "Video_Speech_Actor_07.zip": ("bdd29bfe082f80361ec6b589845c283d", 565652404),
    "Video_Speech_Actor_08.zip": ("bed5f43d9c18e177e34d4bc1ed9b6d77", 562573079),
    "Video_Speech_Actor_09.zip": ("775da349c50bf915a1bbcb37379bd092", 523489249),
    "Video_Speech_Actor_10.zip": ("70199d1c6902f76e17df308d5c41fa01", 565580163),
    "Video_Speech_Actor_11.zip": ("824504aa41a8fd575e5459d5701dd378", 518634370),
    "Video_Speech_Actor_12.zip": ("2a1f0ddc0ca207beedee6ce2ea863ad7", 557928718),
    "Video_Speech_Actor_13.zip": ("c5f2fd4fd77941636947620368c612b5", 501877549),
    "Video_Speech_Actor_14.zip": ("466d31f4cce92a14b1f4ee884bbdf7d7", 552484059),
    "Video_Speech_Actor_15.zip": ("4b3b9bc8473e86f884630f2506684887", 525205576),
    "Video_Speech_Actor_16.zip": ("a63c54570ebbe6bd616d0dced5630f7e", 562416513),
    "Video_Speech_Actor_17.zip": ("8b7ae3e5a85d2874ac8e1195e722e047", 551688845),
    "Video_Speech_Actor_18.zip": ("fef2131ac361da182c0cb85f3d8e8a6c", 565655520),
    "Video_Speech_Actor_19.zip": ("abb97d97d8c4e88c866cee1cea9d06d6", 581121687),
    "Video_Speech_Actor_20.zip": ("5ddfb22770093bafebdefe8faa449f48", 561349264),
    "Video_Speech_Actor_21.zip": ("d810cf2ff6863ef91306fc7a16d74fbb", 590292896),
    "Video_Speech_Actor_22.zip": ("fee55f72c9871401f23d4b167de3217d", 560907466),
    "Video_Speech_Actor_23.zip": ("b31e8c8904e66102e7a951694db752d6", 545177865),
    "Video_Speech_Actor_24.zip": ("eef90e806c9179bc5b4b098d03647ae3", 595799165),
}
MODELS = {  # name: (sha256, bytes, url or None = manual download)
    "face_detection_yunet_2023mar.onnx": (
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", 232589,
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"),
    "r3d101_K_200ep.pth": (
        "328230bb845fa551d95b835d7f96cf29946f794476b690cc0a2e400d6b03f819", 694002287, None),
}
R3D_SOURCE = ("the 'Pre-trained models' Google Drive folder linked in the README of "
              "https://github.com/kenshohara/3D-ResNets-PyTorch "
              "(https://drive.google.com/open?id=1xbYbZ7rpyjftI_KCk6YuL-XrfQDz7Yd4), file r3d101_K_200ep.pth")
CLIPS_PER_ACTOR, ACTORS = 60, 24
MELD_ARCHIVE = ("MELD.Raw.tar.gz", "a56b4407d574195cbce470d86f9c9d72fcfea59b0e34502ecd4babee4a5c613e", 10878146150,
                "https://huggingface.co/datasets/declare-lab/MELD/resolve/main/MELD.Raw.tar.gz")
MELD_TEST = ("test_sent_emo.csv", "test.tar.gz", "README.txt")   # members of MELD.Raw/ that T6 uses
MELD_VIDEOS = "output_repeated_splits_test"
MELD_TEST_ROWS = 2610


def digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verified(path: Path, algorithm: str, expected: str, size: int) -> bool:
    return path.exists() and path.stat().st_size == size and digest(path, algorithm) == expected


def download(url: str, target: Path) -> None:
    partial = target.with_name(target.name + ".partial")
    print(f"downloading {target.name} ...", flush=True)
    with urllib.request.urlopen(url) as response, open(partial, "wb") as out:   # noqa: S310 (fixed https URLs)
        while block := response.read(1 << 20):
            out.write(block)
    partial.rename(target)


def fetch(target: Path, algorithm: str, expected: str, size: int, url: str | None, check: bool) -> bool:
    """True when `target` is present with the pinned hash (downloading it first unless `check`)."""
    if verified(target, algorithm, expected, size):
        print(f"ok       {target.name}")
        return True
    if check or url is None:
        state = "wrong hash or size" if target.exists() else "missing"
        print(f"FAILED   {target.name}: {state}" + ("" if url else f"\n         get it from {R3D_SOURCE}"))
        return False
    target.unlink(missing_ok=True)
    download(url, target)
    if not verified(target, algorithm, expected, size):
        print(f"FAILED   {target.name}: downloaded file does not match the pinned {algorithm}")
        return False
    print(f"ok       {target.name}")
    return True


def unpack(raw: Path, out: Path) -> None:
    """Video zips -> video_speech (audio-video mp4s only), audio zip -> audio_speech. Skips files already there."""
    for name in RAVDESS_ZIPS:
        video = name.startswith("Video")
        folder = out / ("video_speech" if video else "audio_speech")
        with zipfile.ZipFile(raw / name) as archive:
            for member in archive.namelist():
                file = Path(member).name
                if not file.startswith("01-01-" if video else "03-01-"):
                    continue
                target = folder / Path(member).parent.name / file
                if target.exists() and target.stat().st_size == archive.getinfo(member).file_size:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(member))


def unpack_meld(meld: Path) -> None:
    """MELD.Raw.tar.gz -> the test labels and test.tar.gz -> the test mp4s. Skips files already there."""
    missing = [m for m in MELD_TEST if not (meld / m).exists()]
    if missing:
        with tarfile.open(meld / "raw" / MELD_ARCHIVE[0]) as archive:
            for member in archive:
                if member.isfile() and member.name.removeprefix("MELD.Raw/") in missing:
                    member.name = Path(member.name).name
                    archive.extract(member, meld, filter="data")
    (meld / MELD_VIDEOS).mkdir(exist_ok=True)
    with tarfile.open(meld / "test.tar.gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if member.isfile() and name.endswith(".mp4") and not name.startswith("._"):
                target = meld / MELD_VIDEOS / name
                if not (target.exists() and target.stat().st_size == member.size):
                    member.name = name
                    archive.extract(member, meld / MELD_VIDEOS, filter="data")


def count_meld(meld: Path) -> bool:
    labels = meld / "test_sent_emo.csv"
    rows = sum(1 for _ in labels.open(encoding="utf-8")) - 1 if labels.exists() else 0
    videos = len(list((meld / MELD_VIDEOS).glob("dia*_utt*.mp4")))
    good = rows == MELD_TEST_ROWS and videos >= rows   # MELD ships a few extra test mp4s with no label row
    print(f"{'ok' if good else 'FAILED':8} MELD test: {rows} labelled utterances (expected {MELD_TEST_ROWS}), "
          f"{videos} mp4s")
    return good


def count_clips(out: Path) -> bool:
    ok = True
    for folder, pattern in (("video_speech", "01-01-*.mp4"), ("audio_speech", "03-01-*.wav")):
        actors = sorted((out / folder).glob("Actor_*"))
        counts = [len(list(a.glob(pattern))) for a in actors]
        good = len(actors) == ACTORS and all(c == CLIPS_PER_ACTOR for c in counts)
        ok &= good
        print(f"{'ok' if good else 'FAILED':8} RAVDESS/{folder}: {len(actors)} actors, {sum(counts)} files "
              f"(expected {ACTORS} x {CLIPS_PER_ACTOR})")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="verify only, no downloads and no unpacking")
    args = parser.parse_args()
    data = load_paths().raw.parent
    ravdess, models = data / "RAVDESS", data / "models"
    (ravdess / "raw").mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)

    ok = all([fetch(models / name, "sha256", sha, size, url, args.check) for name, (sha, size, url) in MODELS.items()])
    zips_ok = all([fetch(ravdess / "raw" / name, "md5", md5, size, ZENODO.format(name=name), args.check)
                   for name, (md5, size) in RAVDESS_ZIPS.items()])
    if zips_ok and not args.check:
        unpack(ravdess / "raw", ravdess)
    ok &= zips_ok and count_clips(ravdess)
    meld = data / "MELD"
    (meld / "raw").mkdir(parents=True, exist_ok=True)
    meld_ok = fetch(meld / "raw" / MELD_ARCHIVE[0], "sha256", *MELD_ARCHIVE[1:], args.check)
    if meld_ok and not args.check:
        unpack_meld(meld)
    ok &= meld_ok and count_meld(meld)
    print("all inputs verified" if ok else "some inputs are missing or wrong (see FAILED above)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
