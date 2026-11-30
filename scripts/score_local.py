"""Local-only results for T3a's two clients, from the trained T5 models. Scores saved weights; trains nothing.

    python scripts/score_local.py --check    # every check on all six models, writes nothing
    python scripts/score_local.py            # the same checks, then writes runs/local_<corpus>_a-s<split>-<stamp>/

T5 trains model A on one corpus's training actors and selects the epoch on that corpus's validation actors: what
a T3a client would do alone. T5 only tested on the *other* corpus, so this scores the same weights on the test
actors of the corpus they were trained on. See docs/local-only-plan.md.

All six models must pass every check before anything is written:
- same model config and seed as T3a, and exactly the client's training rows (`splits.client_rows`);
- the same audio statistics as that client's, and as those recomputed from the rows;
- the weights reproduce T5's saved predictions on the other corpus, so they are the ones behind the T5 results;
- the new test clips and labels are T3a's for this corpus.
"""
import argparse
import io
import json
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mffer.metrics import CLASSES, INTENSITIES  # noqa: E402

SOURCES = {"cremad": "t5_cremad_to_ravdess_a", "ravdess": "t5_ravdess_to_cremad_a"}   # T3a's client order
FEDERATED = "t3a_fedavg_a"
SPLITS = (0, 1, 2)
DATASET = "v2"
SOURCE_FILES = ("config.yaml", "meta.json", "test.json", "epochs.csv", "predictions.csv", "audio_stats.json",
                "best.weights.h5")
FEDERATED_FILES = ("config.yaml", "meta.json", "predictions.csv", "audio_stats_c0.json", "audio_stats_c1.json")
# Settings that must match between T5 and T3a (the model, and how its best epoch or round is selected)
SHARED_CONFIG = ("dataset", "model", "protocol", "batch_size", "max_epochs", "min_epochs", "patience", "monitor")


class CheckError(Exception):
    """A T5 model is not the local-only counterpart of its T3a client, or its files don't match."""


def require(condition: bool, message: str) -> None:
    """Like assert, but `python -O` can't switch it off."""
    if not condition:
        raise CheckError(message)


# ---------------------------------------------------------------- checks

def find_run(runs_dir: Path, name: str, split: int, files: tuple[str, ...]) -> Path:
    found = sorted(runs_dir.glob(f"{name}-s{split}-*"))
    require(len(found) == 1, f"{name} split {split}: expected one run, found {[p.name for p in found]}")
    missing = [f for f in files if not (found[0] / f).is_file()]
    require(not missing, f"{found[0].name}: missing {', '.join(missing)}")
    return found[0]


def check_no_local_runs(runs_dir: Path) -> None:
    existing = sorted(p.name for p in runs_dir.glob("local_*"))
    require(not existing, f"local-only runs already exist: {existing}")


def check_setup(source: dict, federated: dict, source_meta: dict, federated_meta: dict, split: int) -> None:
    differ = [k for k in SHARED_CONFIG if k not in source or source[k] != federated.get(k)]
    require(not differ, f"split {split}: T5 and T3a configs differ in {differ}")
    for name, meta in (("T5", source_meta), ("T3a", federated_meta)):
        require(meta["split"] == meta["seed"] == split, f"split {split}: {name} has split {meta['split']}, "
                                                        f"seed {meta['seed']}")


def check_train_rows(train: np.ndarray, client: np.ndarray, source_clips: int, client_clips: int) -> None:
    require(np.array_equal(train, client), "T5's training rows are not the client's")
    require(len(train) == source_clips == client_clips,
            f"training clips: {len(train)} rows, T5 saved {source_clips}, T3a's client {client_clips}")


def check_stats(saved: dict, client: dict, recomputed: dict) -> None:
    require(saved == client, "T5's audio statistics are not the client's")
    require(saved["n_frames"] == recomputed["n_frames"]
            and all(np.allclose(saved[k], recomputed[k], rtol=1e-9, atol=0) for k in ("mean", "std")),
            "the audio statistics don't match the training rows")


def as_saved(table: pd.DataFrame) -> pd.DataFrame:
    """`table` as text, as predictions.csv stores it."""
    return read_table(io.StringIO(table.to_csv(index=False)))


def read_table(file) -> pd.DataFrame:
    return pd.read_csv(file, dtype=str, keep_default_na=False)


def check_labels(new: pd.DataFrame, saved: pd.DataFrame) -> None:
    """Same clips in the same order, with the same corpus, actors, masks and true labels."""
    columns = ["clip_id", "corpus", "actor_id",
               *(f"{head}_{part}" for head in CLASSES for part in ("mask", "true"))]
    for column in columns:
        require(list(new[column]) == list(saved[column]), f"test clips or labels differ in {column}")


def check_predictions(new: pd.DataFrame, saved: pd.DataFrame) -> None:
    """The same predictions on the same clips: classes exactly, intensities up to rounding on the device."""
    check_labels(new, saved)
    for head in CLASSES:
        differ = int((new[f"{head}_pred"].to_numpy() != saved[f"{head}_pred"].to_numpy()).sum())
        require(differ == 0, f"{head}: {differ} of {len(saved)} saved predictions not reproduced")
    for head in INTENSITIES:
        a, b = (t[f"{head}_pred"].astype(float).to_numpy() for t in (new, saved))
        require(np.allclose(a, b, rtol=0, atol=1e-3), f"{head}: saved predictions not reproduced")


# ---------------------------------------------------------------- scoring

def score_model(runs_dir: Path, data, corpus: str, split: int) -> dict:
    """Check one T5 model, then score it on its own corpus. Returns the new run's files, {name: content}."""
    import keras
    import tensorflow as tf
    import yaml

    from mffer import device
    from mffer.data.pipeline import AudioStats, fit_stats, make_dataset
    from mffer.data.splits import client_rows, rows
    from mffer.metrics import compute, predictions_table
    from mffer.models import build_model, spec_from_config
    from mffer.train import corpus_rows, git_version

    started = datetime.now().isoformat()
    client = list(SOURCES).index(corpus)
    source = find_run(runs_dir, SOURCES[corpus], split, SOURCE_FILES)
    federated = find_run(runs_dir, FEDERATED, split, FEDERATED_FILES)
    config, fed_config = (yaml.safe_load((run / "config.yaml").read_text()) for run in (source, federated))
    meta, fed_meta = (json.loads((run / "meta.json").read_text()) for run in (source, federated))
    result = json.loads((source / "test.json").read_text())
    check_setup(config, fed_config, meta, fed_meta, split)
    require(config["corpus"]["train"] == corpus, f"{source.name}: not trained on {corpus}")
    require(fed_config["federated"] == {"clients": len(SOURCES), "partition": "corpus"},
            f"{federated.name}: not plain FedAvg with one client per corpus")

    parts = [rows(data.clips, split, part, DATASET) for part in ("train", "val", "test")]
    train, _, other = corpus_rows(data, *parts, config["corpus"])
    own = parts[2][data.clips["corpus"].to_numpy()[parts[2]] == corpus]
    clients = client_rows(data.clips, split, len(SOURCES), "corpus", DATASET)
    check_train_rows(train, clients[client], meta["train_clips"], fed_meta["clients"][client]["clips"])

    spec = spec_from_config(config["model"])
    stats = AudioStats.load(source / "audio_stats.json")
    check_stats(vars(stats), vars(AudioStats.load(federated / f"audio_stats_c{client}.json")),
                vars(fit_stats(data, train, spec.audio_features)))

    keras.backend.clear_session()
    model = build_model(spec)
    model.load_weights(source / "best.weights.h5")

    def predict(test: np.ndarray) -> pd.DataFrame:
        outputs = model.predict(make_dataset(data, test, spec, stats, training=False), verbose=0)
        return predictions_table(data.clips, test, data.targets, data.weights, outputs)

    check_predictions(as_saved(predict(other)), read_table(source / "predictions.csv"))
    table = predict(own)
    saved = read_table(federated / "predictions.csv")
    check_labels(as_saved(table), saved[saved["corpus"] == corpus])

    name = f"local_{corpus}_a"
    new_config = {**config, "name": name, "corpus": {"train": corpus, "test": corpus},
                  "source_run": source.name, "evaluation_only": True}
    copied = ("parameters", "model_bytes", "train_clips", "coverage", "loss_weights_applied")
    new_meta = {"split": split, "seed": meta["seed"], "source_run": source.name, "source_git": meta["git"],
                "federated_run": federated.name, "client": client, "evaluation_only": True, "git": git_version(),
                "tensorflow": tf.__version__, "keras": keras.__version__, "device": device.current(),
                "gpu": device.names(), **{k: meta[k] for k in copied}, "started": started,
                "finished": datetime.now().isoformat()}
    new_result = {**{k: result[k] for k in ("best_epoch", "epochs_run", "val_at_best")},
                  "source_run": source.name, "test": compute(table)}
    return {"predictions.csv": table.to_csv(index=False), "test.json": json.dumps(new_result, indent=1),
            "meta.json": json.dumps(new_meta, indent=1), "config.yaml": yaml.safe_dump(new_config, sort_keys=False),
            "epochs.csv": (source / "epochs.csv").read_text(),
            "audio_stats.json": (source / "audio_stats.json").read_text()}


def score_all(runs_dir: Path, data, score=score_model) -> dict[str, dict]:
    """{"local_<corpus>_a-s<split>": files} for all six models. Writes nothing, so a failure leaves no runs."""
    check_no_local_runs(runs_dir)
    results = {}
    for corpus in SOURCES:
        for split in SPLITS:
            results[f"local_{corpus}_a-s{split}"] = score(runs_dir, data, corpus, split)
            print(f"{corpus} split {split}: all checks passed", flush=True)
    return results


def write_runs(runs_dir: Path, results: dict[str, dict], stamp: str) -> list[Path]:
    """Write every run to a temporary folder first, so an interrupted write leaves no partial run."""
    check_no_local_runs(runs_dir)
    staging = Path(tempfile.mkdtemp(prefix="tmp-local-", dir=runs_dir))
    try:
        for name, files in results.items():
            (staging / f"{name}-{stamp}").mkdir()
            for file, content in files.items():
                (staging / f"{name}-{stamp}" / file).write_text(content)
        return [folder.rename(runs_dir / folder.name) for folder in sorted(staging.iterdir())]
    finally:
        shutil.rmtree(staging)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="run every check and write nothing")
    args = parser.parse_args()

    from mffer import device
    from mffer.config import load_paths
    from mffer.data.pipeline import Cremad

    print(f"device: {device.configure()} {device.names()}")
    runs_dir = load_paths().runs
    try:
        results = score_all(runs_dir, Cremad(dataset=DATASET))
        if args.check:
            print("all six models passed; nothing written (--check)")
            return 0
        for folder in write_runs(runs_dir, results, f"{datetime.now():%Y%m%d-%H%M}"):
            print(f"wrote {folder.name}")
    except CheckError as error:
        print(f"CHECK FAILED, nothing written: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
