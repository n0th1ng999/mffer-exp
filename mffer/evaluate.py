"""T6: score already-trained runs on a dataset they never saw (ADR 0030), with no training, tuning or selection on it.

    python -m mffer.evaluate configs/v2/t6_meld.yaml
    python -m mffer.evaluate configs/v2/t6_meld.yaml --name t6_dry    # a scratch run name (dry run)

The config names the evaluation `dataset` (MELD: mffer.data.meld) and the `candidates`: training configs whose
runs may be evaluated. The one evaluated is the candidate with the highest mean validation score (`val_score`,
protocol 4) over its counted runs, with every split finished. Only validation decides; test and the
evaluation data never do. Each of its split runs is then scored once on every clip of the dataset:
- with the run's best weights (`best.weights.h5`) and the audio statistics it used at test time (`audio_stats.json`);
- outputs go to `runs/<name>-s<split>-<stamp>/`, in the shape of a trained run (`config.yaml`, `meta.json`,
  `predictions.csv`, `test.json`). mffer.report and scripts/render_results.py therefore read them unchanged.
  `test.json` keeps the source run's best epoch and validation scores.
- `test.valence_vs_sentiment`: macro-F1 of the predicted valence against the dataset's own annotated `sentiment`
  (MELD), on every clip, including those whose emotion has no class here (surprise).
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import yaml

from mffer import device
from mffer.config import load_paths, load_run_config
from mffer.data.cremad import VALENCES
from mffer.data.pipeline import AudioStats, Cremad, make_dataset
from mffer.metrics import SCORE, compute, macro_f1, predictions_table
from mffer.models import build_model, spec_from_config
from mffer.report import load_runs
from mffer.train import git_version

N_SPLITS = 3


def select(runs: pd.DataFrame, candidates: list[str]) -> tuple[str, pd.DataFrame, dict[str, float]]:
    """The candidate config with the highest mean validation score over its counted runs (all splits finished),
    its counted runs, and every eligible candidate's mean. Reads only `val_at_best` (validation)."""
    means, chosen = {}, {}
    for name in candidates:
        counted = runs[(runs.config == name) & (runs.status == "counted")] if len(runs) else runs
        if sorted(counted.split) != list(range(N_SPLITS)):
            continue                                   # not finished on every split: not eligible
        scores = [json.loads((load_paths().runs / r / "test.json").read_text())["val_at_best"][SCORE]
                  for r in counted.run]
        means[name], chosen[name] = float(np.mean(scores)), counted.sort_values("split")
    assert means, f"no candidate is finished on all {N_SPLITS} splits: {candidates}"
    best = max(means, key=means.get)
    return best, chosen[best], means


def evaluate(source: Path, data: Cremad, config: dict, name: str, selection: dict) -> Path:
    src_config = yaml.safe_load((source / "config.yaml").read_text())
    src_meta = json.loads((source / "meta.json").read_text())
    src_result = json.loads((source / "test.json").read_text())
    spec = spec_from_config(src_config["model"])
    stats = AudioStats.load(source / "audio_stats.json")
    model = build_model(spec)
    model.load_weights(source / "best.weights.h5")
    rows = np.arange(len(data.clips))

    start = time.perf_counter()
    outputs = model.predict(make_dataset(data, rows, spec, stats, training=False), verbose=0)
    ms = 1000 * (time.perf_counter() - start) / len(rows)
    table = predictions_table(data.clips, rows, data.targets, data.weights, outputs)
    result = compute(table)
    if "sentiment" in data.clips:
        table["sentiment"] = data.clips["sentiment"].to_numpy()
        result["valence_vs_sentiment"] = {"n": len(table), "macro_f1": macro_f1(
            table.sentiment, table.displayed_valence_pred, VALENCES),
            "accuracy": float((table.sentiment == table.displayed_valence_pred).mean())}

    run_dir = load_paths().runs / f"{name}-s{src_meta['split']}-{datetime.now():%Y%m%d-%H%M}"
    run_dir.mkdir(parents=True)
    table.to_csv(run_dir / "predictions.csv", index=False)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(
        {**src_config, "name": name, "dataset": config["dataset"], "source_run": source.name,
         "evaluation_only": True}, sort_keys=False))
    media = data.processed / "media.csv"
    meta = {"config_file": config["file"], "split": src_meta["split"], "seed": src_meta["seed"],
            "source_run": source.name, "source_config": src_config["name"], "selection": selection,
            "git": git_version(), "device": device.current(), "gpu": device.names(),
            "parameters": src_meta.get("parameters"), "model_bytes": src_meta.get("model_bytes"),
            "update_bytes": src_meta.get("update_bytes"), "clips": len(rows),
            "face_share": float(pd.read_csv(media).face_share.mean()) if media.exists() else None,
            "inference_ms_per_clip": ms, "started": datetime.now().isoformat()}
    (run_dir / "test.json").write_text(json.dumps(
        {"best_epoch": src_result["best_epoch"], "epochs_run": src_result["epochs_run"],
         "val_at_best": src_result["val_at_best"], "source_run": source.name, "test": result}, indent=1))
    meta["finished"] = datetime.now().isoformat()
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--name", help="run name instead of the config's (e.g. a dry run)")
    args = parser.parse_args()
    print(f"device: {device.configure()} {device.names()}")
    config = {**load_run_config(args.config), "file": str(args.config)}
    best, runs, means = select(load_runs(load_paths().runs), config["candidates"])
    print("mean val_score per eligible candidate: " + ", ".join(f"{k} {v:.4f}" for k, v in means.items()))
    print(f"evaluating {best} ({', '.join(runs.run)}) on {config['dataset']}")
    data = Cremad(dataset=config["dataset"])
    for run in runs.run:
        keras.backend.clear_session()
        run_dir = evaluate(load_paths().runs / run, data, config, args.name or config["name"],
                           {"chosen": best, "mean_val_score": means})
        test = json.loads((run_dir / "test.json").read_text())["test"]
        extra = test.get("valence_vs_sentiment", {}).get("macro_f1")
        print(f"{run_dir.name}: valence F1 {test['displayed_valence']['macro_f1']:.3f}, emotion F1 "
              f"{test['displayed_emotion']['macro_f1']:.3f}" + (f", valence vs sentiment {extra:.3f}" if extra else ""))


if __name__ == "__main__":
    main()
