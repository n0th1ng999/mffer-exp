"""T6 invariants (ADR 0030): MELD's labels follow the V2 schema (surprise masked, valence from the emotion), and the
model evaluated on MELD is chosen on validation only."""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from mffer.data.cremad import VALENCE
from mffer.data.meld import labels_to_clips
from mffer.report import load_runs

V2_COLUMNS = ["clip_id", "actor_id", "sentence", "displayed_emotion", "displayed_level", "displayed_valence",
              "displayed_intensity", "perceived_vote", "perceived_emotion", "perceived_intensity", "perceived_raters",
              "age", "sex", "has_video", "corpus", "video", "wav"]


def test_meld_labels_follow_the_v2_schema_with_surprise_masked():
    table = pd.DataFrame({"Utterance": list("abcdefg"), "Speaker": ["Ross", "Rachel", "Gunther", "Ross", "Joey",
                                                                       "Monica", "Phoebe"],
                          "Emotion": ["joy", "surprise", "anger", "neutral", "sadness", "fear", "disgust"],
                          "Sentiment": ["positive", "positive", "negative", "neutral", "negative", "negative",
                                        "negative"],
                          "Dialogue_ID": [0, 0, 1, 1, 2, 2, 3], "Utterance_ID": [0, 1, 0, 1, 0, 1, 0]})
    clips = labels_to_clips(table)
    assert list(clips.columns[:len(V2_COLUMNS)]) == V2_COLUMNS
    assert list(clips.displayed_emotion.fillna("-")) == ["HAP", "-", "ANG", "NEU", "SAD", "FEA", "DIS"]
    rated = clips.displayed_emotion.notna()
    assert (clips.displayed_valence[rated] == clips.displayed_emotion[rated].map(VALENCE)).all()
    assert clips.displayed_valence[~rated].isna().all()                 # surprise: no emotion, no valence
    assert list(clips.sentiment) == list(table.Sentiment)                # the secondary label, on every clip
    assert clips.loc[clips.speaker == "Gunther", "sex"].item() == "Unknown"
    assert clips.loc[clips.speaker == "Rachel", "sex"].item() == "Female"
    assert clips.actor_id.min() >= 3000 and clips.groupby("speaker").actor_id.nunique().eq(1).all()
    assert clips.clip_id.iloc[1] == "meld_dia0_utt1" and clips.video.iloc[1].endswith("dia0_utt1.mp4")
    assert clips[["displayed_intensity", "perceived_emotion", "perceived_intensity"]].isna().all().all()


def _fake_run(runs, name, split, val, test, stamp="20261127-0100"):
    run = runs / f"{name}-s{split}-{stamp}"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump({"name": name, "model": {"preset": "d2"}, "protocol": 4,
                                                     "monitor": "val_score"}))
    (run / "meta.json").write_text(json.dumps({"split": split, "device": "cuda"}))
    (run / "test.json").write_text(json.dumps({"best_epoch": 1, "epochs_run": 1, "val_at_best": {"val_score": val},
                                               "test": {"score": {"score": test}}}))


def test_the_evaluated_model_is_chosen_on_validation_only(tmp_path, monkeypatch):
    import mffer.evaluate as ev
    runs = tmp_path / "runs"
    for split in range(3):
        _fake_run(runs, "fed_val_best", split, val=0.70, test=0.50)    # best on validation, worse on test
        _fake_run(runs, "fed_test_best", split, val=0.60, test=0.90)
    _fake_run(runs, "fed_unfinished", 0, val=0.99, test=0.99)           # not on every split: not eligible
    monkeypatch.setattr(ev, "load_paths", lambda: type("P", (), {"runs": runs})())
    table = load_runs(runs)
    assert set(table.loc[table.config.str.startswith("fed"), "status"]) == {"counted"}
    best, chosen, means = ev.select(table, ["fed_val_best", "fed_test_best", "fed_unfinished"])
    assert best == "fed_val_best" and list(chosen.split) == [0, 1, 2]
    assert set(means) == {"fed_val_best", "fed_test_best"} and means["fed_val_best"] == pytest.approx(0.70)
    with pytest.raises(AssertionError):
        ev.select(table, ["fed_unfinished"])
    assert np.isclose(means["fed_test_best"], 0.60)
