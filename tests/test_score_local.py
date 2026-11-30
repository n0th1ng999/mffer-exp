"""scripts/score_local.py: each check stops on a mismatch, and a failure leaves no run behind. Made-up data only;
the checks on the real weights are `python scripts/score_local.py --check`."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mffer.data.splits import partition
from mffer.train import corpus_rows

_spec = importlib.util.spec_from_file_location(
    "score_local", Path(__file__).resolve().parents[1] / "scripts" / "score_local.py")
sl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sl)


def test_t5_training_rows_are_the_t3a_clients():
    clips = pd.DataFrame({"corpus": ["ravdess", "cremad", "cremad", "ravdess", "cremad", "ravdess"]})
    train, val, test = np.array([0, 1, 2, 3]), np.array([4]), np.array([5])
    clients = partition(clips, train, 2, "corpus", seed=0)
    for client, (corpus, source) in enumerate(sl.SOURCES.items()):
        other = next(c for c in sl.SOURCES if c != corpus)
        assert source == f"t5_{corpus}_to_{other}_a"
        own, _, _ = corpus_rows(SimpleNamespace(clips=clips), train, val, test, {"train": corpus, "test": other})
        sl.check_train_rows(own, clients[client], 2, 2)
        with pytest.raises(sl.CheckError, match="not the client's"):
            sl.check_train_rows(own, clients[1 - client], 2, 2)
        with pytest.raises(sl.CheckError, match="training clips"):
            sl.check_train_rows(own, clients[client], 2, 3)


def test_setup_must_match():
    config = {key: 1 for key in sl.SHARED_CONFIG}
    meta = {"split": 1, "seed": 1}
    sl.check_setup(config, dict(config), meta, dict(meta), 1)
    for key in sl.SHARED_CONFIG:
        with pytest.raises(sl.CheckError, match=key):
            sl.check_setup(config, config | {key: 2}, meta, meta, 1)
    with pytest.raises(sl.CheckError, match="T3a has split 1, seed 0"):
        sl.check_setup(config, config, meta, meta | {"seed": 0}, 1)


def test_audio_statistics_must_match_the_client_and_the_rows():
    stats = {"mean": [1.0, 2.0], "std": [3.0, 4.0], "n_frames": 10}
    sl.check_stats(stats, dict(stats), stats | {"mean": [1.0 + 1e-13, 2.0]})   # recomputing may differ in the last bit
    with pytest.raises(sl.CheckError, match="not the client's"):
        sl.check_stats(stats, stats | {"mean": [1.1, 2.0]}, stats)
    for changed in ({"std": [3.0, 4.1]}, {"n_frames": 11}):
        with pytest.raises(sl.CheckError, match="training rows"):
            sl.check_stats(stats, stats, stats | changed)


def _table():
    table = pd.DataFrame({"clip_id": ["a", "b"], "corpus": "ravdess", "actor_id": [1, 2]})
    for head, classes in sl.CLASSES.items():
        missing = head == "perceived_emotion"   # as on RAVDESS
        table[f"{head}_mask"] = 0 if missing else 1
        table[f"{head}_true"] = "" if missing else classes[0]
        table[f"{head}_pred"] = classes[0]
    for head in sl.INTENSITIES:
        table[f"{head}_pred"] = np.float32([0.25, 0.5])
    return table


def test_saved_predictions_must_be_reproduced(tmp_path):
    table = _table()
    table.to_csv(tmp_path / "predictions.csv", index=False)
    saved = sl.read_table(tmp_path / "predictions.csv")
    sl.check_predictions(sl.as_saved(table), saved)
    sl.check_predictions(sl.as_saved(table.assign(displayed_intensity_pred=[0.2501, 0.5])), saved)
    for column, values in (("displayed_emotion_pred", ["SAD", "ANG"]), ("displayed_intensity_pred", [0.3, 0.5]),
                           ("displayed_emotion_true", ["SAD", "ANG"]), ("clip_id", ["a", "c"])):
        with pytest.raises(sl.CheckError):
            sl.check_predictions(sl.as_saved(table.assign(**{column: values})), saved)
    with pytest.raises(sl.CheckError, match="clip_id"):
        sl.check_labels(sl.as_saved(table.iloc[:1]), saved)


def test_find_run_needs_exactly_one_complete_run(tmp_path):
    with pytest.raises(sl.CheckError, match="expected one run"):
        sl.find_run(tmp_path, "t5", 0, ())
    (tmp_path / "t5-s0-20260101-0000").mkdir()
    with pytest.raises(sl.CheckError, match="missing best.weights.h5"):
        sl.find_run(tmp_path, "t5", 0, ("best.weights.h5",))
    assert sl.find_run(tmp_path, "t5", 0, ()).name == "t5-s0-20260101-0000"
    (tmp_path / "t5-s0-20260102-0000").mkdir()
    with pytest.raises(sl.CheckError, match="expected one run"):
        sl.find_run(tmp_path, "t5", 0, ())


def test_all_six_are_written_without_weights_and_never_twice(tmp_path):
    results = sl.score_all(tmp_path, None, score=lambda *_: {"meta.json": "{}"})
    assert not list(tmp_path.iterdir())   # scoring alone (--check) writes nothing
    written = sl.write_runs(tmp_path, results, "20260101-0000")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(p.name for p in written) == sorted(
        f"local_{corpus}_a-s{split}-20260101-0000" for corpus in ("cremad", "ravdess") for split in range(3))
    assert {f.name for run in written for f in run.iterdir()} == {"meta.json"}
    with pytest.raises(sl.CheckError, match="already exist"):
        sl.score_all(tmp_path, None, score=lambda *_: {})
    with pytest.raises(sl.CheckError, match="already exist"):
        sl.write_runs(tmp_path, results, "20260102-0000")


def test_a_failure_leaves_nothing_behind(tmp_path):
    def fail_on_the_last(runs_dir, data, corpus, split):
        sl.require((corpus, split) != ("ravdess", 2), "made-up failure")
        return {}

    with pytest.raises(sl.CheckError, match="made-up failure"):
        sl.score_all(tmp_path, None, score=fail_on_the_last)
    with pytest.raises(TypeError):   # an interrupted write
        sl.write_runs(tmp_path, {"local_cremad_a-s0": {"meta.json": "{}"}, "local_cremad_a-s1": {"meta.json": None}},
                      "20260101-0000")
    assert not list(tmp_path.iterdir())
