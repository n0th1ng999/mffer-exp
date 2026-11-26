"""MELD test split for T6, the zero-shot test on data from outside the studio (ADR 0030). It is never used for
training, tuning or model selection. Everything lives in `<processed>/meld/`; raw files in `<data>/MELD/`
(scripts/fetch_data.py).

    python -m mffer.data.meld wavs        # first: 16 kHz mono wavs from the mp4s (ffmpeg; librosa here can't read mp4)
    python -m mffer.data.meld index       # clips.csv: MELD test utterances, V2 label schema; skipped.csv
    python -m mffer.data.meld features    # features.h5 + media.csv, exactly the T0 contract (mffer.data.v2.extract)

Poria et al. (2019), MELD: TV dialogue from *Friends*, licence GPL-3.0. Only `test_sent_emo.csv` and its videos
are read.

Labels (the columns of mffer.data.v2, so the pipeline and metrics are unchanged):
- Emotion: neutral, joy, sadness, anger, fear, disgust -> NEU, HAP, SAD, ANG, FEA, DIS. Surprise has no class in
  our models (RAVDESS's surprised was dropped too): its emotion and valence are NaN (masked), but the clip is kept
  for the secondary valence measure.
- displayed_valence: from the emotion with mffer.data.cremad.VALENCE, the definition the models were trained on.
  `sentiment`: MELD's own annotated sentiment (negative, neutral, positive), on every clip including surprise.
- No intensity, perceived labels or age (NaN, masked per head, ADR 0006). sex: the six main characters; others
  "Unknown". actor_id: 3000 + the speaker's index in sorted order; displayed_level "XX".
- A clip whose mp4 or wav is missing or decodes to no frames is left out and listed in skipped.csv, never
  zero-filled.
"""
import argparse
import subprocess
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from mffer.config import load_paths
from mffer.data.cremad import VALENCE
from mffer.data.v2 import write_features

MELD_EMOTION = {"neutral": "NEU", "joy": "HAP", "sadness": "SAD", "anger": "ANG", "fear": "FEA", "disgust": "DIS"}
MAIN_CAST = {"Rachel": "Female", "Monica": "Female", "Phoebe": "Female",
             "Ross": "Male", "Chandler": "Male", "Joey": "Male"}
MELD_ACTOR_OFFSET = 3000
VIDEO_DIR = "MELD/output_repeated_splits_test"   # relative to the data directory
WAV_DIR = "MELD/wav_test"
LABELS = "MELD/test_sent_emo.csv"


def directory():
    return load_paths().processed / "meld"


def data_root():
    return load_paths().raw.parent


def labels_to_clips(table: pd.DataFrame) -> pd.DataFrame:
    """test_sent_emo.csv rows -> clips.csv rows (all of them; files are checked separately)."""
    speakers = {s: MELD_ACTOR_OFFSET + i for i, s in enumerate(sorted(table.Speaker.unique()))}
    emotion = table.Emotion.str.lower().map(MELD_EMOTION)              # surprise -> NaN
    stem = "dia" + table.Dialogue_ID.astype(str) + "_utt" + table.Utterance_ID.astype(str)
    return pd.DataFrame({
        "clip_id": "meld_" + stem, "actor_id": table.Speaker.map(speakers), "sentence": "MELD",
        "displayed_emotion": emotion, "displayed_level": "XX", "displayed_valence": emotion.map(VALENCE),
        "displayed_intensity": np.nan, "perceived_vote": np.nan, "perceived_emotion": np.nan,
        "perceived_intensity": np.nan, "perceived_raters": np.nan, "age": np.nan,
        "sex": table.Speaker.map(MAIN_CAST).fillna("Unknown"), "has_video": True, "corpus": "meld",
        "video": VIDEO_DIR + "/" + stem + ".mp4", "wav": WAV_DIR + "/" + stem + ".wav",
        "sentiment": table.Sentiment.str.lower(), "meld_emotion": table.Emotion.str.lower(),
        "speaker": table.Speaker, "utterance": table.Utterance,
    })


def _probe(video: str) -> int:
    capture = cv2.VideoCapture(str(data_root() / video))
    ok, _ = capture.read()
    capture.release()
    return int(ok)


def build_index(workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    clips = labels_to_clips(pd.read_csv(data_root() / LABELS))
    assert clips.clip_id.is_unique
    assert (data_root() / WAV_DIR).is_dir(), "run `python -m mffer.data.meld wavs` first (index checks every wav)"
    with Pool(workers) as pool:
        readable = np.array(pool.map(_probe, clips.video, chunksize=16), bool)
    has_wav = clips.wav.map(lambda w: (data_root() / w).exists()).to_numpy()
    reason = np.where(~readable, "video decodes to no frames or is missing", np.where(~has_wav, "no wav", ""))
    skipped = clips.assign(reason=reason)[reason != ""][["clip_id", "video", "reason"]]
    return clips[reason == ""].reset_index(drop=True), skipped


def _to_wav(video: str) -> str:
    root = data_root()
    target = root / video.replace(VIDEO_DIR, WAV_DIR).replace(".mp4", ".wav")
    if target.exists():
        return ""
    done = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(root / video),
                           "-vn", "-ac", "1", "-ar", "16000", str(target)], capture_output=True, text=True)
    return "" if done.returncode == 0 else f"{video}: {done.stderr.strip()[-200:]}"


def write_wavs(workers: int) -> None:
    table = labels_to_clips(pd.read_csv(data_root() / LABELS))
    (data_root() / WAV_DIR).mkdir(parents=True, exist_ok=True)
    videos = [v for v in table.video if (data_root() / v).exists()]
    with Pool(workers) as pool:
        errors = [e for e in tqdm(pool.imap(_to_wav, videos, chunksize=8), total=len(videos), desc="wavs") if e]
    print(f"{len(videos) - len(errors)} wavs, {len(errors)} failed" + "".join(f"\n  {e}" for e in errors[:10]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["index", "wavs", "features"])
    parser.add_argument("--limit", type=int, help="features: only the first N clips (a check file)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    directory().mkdir(parents=True, exist_ok=True)
    if args.step == "index":
        clips, skipped = build_index(args.workers)
        clips.to_csv(directory() / "clips.csv", index=False)
        skipped.to_csv(directory() / "skipped.csv", index=False)
        print(f"wrote {directory() / 'clips.csv'}: {len(clips)} clips, {len(skipped)} skipped")
        print(clips.displayed_emotion.fillna("(surprise)").value_counts().to_string())
    elif args.step == "wavs":
        write_wavs(args.workers)
    else:
        write_features(args.limit, args.workers, out=directory())


if __name__ == "__main__":
    main()
