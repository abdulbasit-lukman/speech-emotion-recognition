"""Train and evaluate speech emotion recognition on RAVDESS.

Headline protocol (actor-independent): 16 actors train / 4 validation /
4 test, sex-balanced, zero actor overlap (asserted). Candidate classifiers
are compared on the validation actors; the winner is retrained on
train+validation actors and evaluated once on the test actors.

For contrast, the same winning model class is also trained/evaluated on a
naive random recording-level split, where every actor appears in both train
and test. That number is reported only to quantify the leakage effect --
it is not an estimate of performance on a new speaker.

Usage:
    python train.py --smoke   # 4 actors, verifies the pipeline end to end
    python train.py           # full run (features cached in data/)
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from src.data import LABELS, discover
from src.features import utterance_vector
from src.figures import (confusion_matrix_svg, mfcc_example_svg,
                         per_class_f1_svg, split_comparison_svg)
from src.model import candidates, evaluate

ROOT = Path(__file__).resolve().parent
SEED = 42


def load_features(recordings, cache: Path):
    """Extract utterance vectors, caching to ``cache`` keyed by filename."""
    names = [r.path.name for r in recordings]
    if cache.exists():
        blob = np.load(cache, allow_pickle=True)
        if list(blob["names"]) == names:
            return blob["X"], list(blob["feature_names"])
    vectors, feature_names = [], None
    for i, rec in enumerate(recordings):
        vec, feature_names = utterance_vector(rec.path)
        vectors.append(vec)
        if (i + 1) % 200 == 0:
            print(f"  features {i + 1}/{len(recordings)}")
    X = np.vstack(vectors)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, names=np.array(names),
                        feature_names=np.array(feature_names))
    return X, feature_names


def actor_split(actors: list[int], seed: int = SEED):
    """Sex-balanced 16/4/4 actor split (odd actors male, even female)."""
    rng = np.random.default_rng(seed)
    male = [a for a in actors if a % 2 == 1]
    female = [a for a in actors if a % 2 == 0]
    rng.shuffle(male)
    rng.shuffle(female)
    # Per sex: 8 train / 2 validation / 2 test.
    train = sorted(male[:8] + female[:8])
    val = sorted(male[8:10] + female[8:10])
    test = sorted(male[10:] + female[10:])
    assert not (set(train) & set(val)) and not (set(train) & set(test)) \
        and not (set(val) & set(test)), "actor overlap between splits"
    return train, val, test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="tiny subset (actors 1-6) to verify the pipeline")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    start = time.time()

    recordings = discover(args.data_dir)
    if args.smoke:
        recordings = [r for r in recordings if r.actor <= 6]
    actors = sorted({r.actor for r in recordings})
    y = np.array([r.emotion for r in recordings])
    actor_of = np.array([r.actor for r in recordings])
    print(f"{len(recordings)} recordings, {len(actors)} actors, "
          f"classes: {dict(Counter(y))}")

    cache = ROOT / "data" / ("features_cache_smoke.npz" if args.smoke
                             else "features_cache.npz")
    X, feature_names = load_features(recordings, cache)
    print(f"Feature matrix {X.shape}")

    if args.smoke:
        train_a, val_a, test_a = [1, 2, 3, 4], [5], [6]
    else:
        train_a, val_a, test_a = actor_split(actors)
    idx = {name: np.flatnonzero(np.isin(actor_of, group))
           for name, group in [("train", train_a), ("val", val_a),
                               ("test", test_a)]}
    print(f"Actors train={train_a} val={val_a} test={test_a}")
    print({k: len(v) for k, v in idx.items()})

    # --- Model selection on validation actors only ---
    val_results = {}
    for name, model in candidates(SEED).items():
        model.fit(X[idx["train"]], y[idx["train"]])
        val_results[name] = evaluate(y[idx["val"]],
                                     model.predict(X[idx["val"]]))
        print(f"  {name}: val macro-F1 {val_results[name]['macro_f1']:.4f} "
              f"acc {val_results[name]['accuracy']:.4f}")
    winner = max(val_results, key=lambda n: val_results[n]["macro_f1"])
    print(f"Selected on validation actors: {winner}")

    # --- Retrain winner on train+val actors, evaluate once on test actors ---
    trainval = np.concatenate([idx["train"], idx["val"]])
    final = candidates(SEED)[winner]
    final.fit(X[trainval], y[trainval])
    test_metrics = evaluate(y[idx["test"]], final.predict(X[idx["test"]]))
    print(f"TEST (held-out actors {test_a}): acc {test_metrics['accuracy']:.4f} "
          f"balanced-acc {test_metrics['balanced_accuracy']:.4f} "
          f"macro-F1 {test_metrics['macro_f1']:.4f}")

    # --- Leaky comparison: random recording split, same model class ---
    rng_idx = np.arange(len(y))
    tr, te = train_test_split(rng_idx, test_size=len(idx["test"]) / len(y),
                              random_state=SEED, stratify=y)
    leaky = candidates(SEED)[winner]
    leaky.fit(X[tr], y[tr])
    random_metrics = evaluate(y[te], leaky.predict(X[te]))
    print(f"Random-split comparison: acc {random_metrics['accuracy']:.4f} "
          f"macro-F1 {random_metrics['macro_f1']:.4f}")

    results = {
        "dataset": "RAVDESS speech (Audio_Speech_Actors_01-24), Zenodo "
                   "record 1188976, CC BY-NC-SA 4.0 (Zenodo metadata)",
        "n_recordings": int(len(recordings)),
        "n_actors": len(actors),
        "class_counts": dict(Counter(y.tolist())),
        "n_features": int(X.shape[1]),
        "feature_names": feature_names,
        "seed": SEED,
        "actor_split": {"train_actors": train_a, "val_actors": val_a,
                        "test_actors": test_a,
                        "train_n": int(len(idx["train"])),
                        "val_n": int(len(idx["val"])),
                        "test_n": int(len(idx["test"]))},
        "validation_model_selection": {
            name: {k: m[k] for k in ("accuracy", "balanced_accuracy",
                                      "macro_f1", "weighted_f1")}
            for name, m in val_results.items()},
        "selected_model": winner,
        "test_actor_independent": test_metrics,
        "random_split_comparison_leaky": {
            k: random_metrics[k] for k in
            ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
             "per_class", "confusion_matrix", "confusion_labels")},
        "runtime_seconds": round(time.time() - start, 1),
    }

    out = ROOT / "results" / ("metrics_smoke.json" if args.smoke
                              else "metrics.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out}")

    if not args.smoke:
        fig_dir = ROOT / "figures"
        fig_dir.mkdir(exist_ok=True)
        confusion_matrix_svg(
            test_metrics["confusion_matrix"], fig_dir / "confusion_matrix.svg",
            "Confusion matrix — held-out actors (counts / row share)")
        per_class_f1_svg(test_metrics["per_class"],
                         fig_dir / "per_class_f1.svg")
        split_comparison_svg(test_metrics, random_metrics,
                             fig_dir / "split_comparison.svg")
        examples = []
        for emotion in ("angry", "sad"):
            rec = next(r for r in recordings
                       if r.emotion == emotion and r.actor == test_a[0]
                       and r.intensity == "strong")
            examples.append((f"{emotion} (actor {rec.actor})", rec.path))
        mfcc_example_svg(examples, fig_dir / "mfcc_examples.svg")
        print(f"Wrote figures to {fig_dir}")


if __name__ == "__main__":
    main()
