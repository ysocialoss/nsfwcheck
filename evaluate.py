"""Measure the moderation models on your own labeled images.

Put images in folders named after their label (any folder may be missing):

    data/safe/...   data/nsfw/...   data/gore/...

Then run:

    python evaluate.py data                 # current models
    python evaluate.py data --baseline      # also the old Falconsai model
    python evaluate.py data --csv out.csv   # per-image scores for review

For each detector it prints precision/recall at the configured threshold, the
threshold with the best F1 on your data (use it as NSFW_THRESHOLD or
GORE_THRESHOLD), and the time per image.
"""

import argparse
import csv
import statistics
import time
from pathlib import Path

from prepare_models import is_prepared, model_dir, prepare
from moderation import GORE_THRESHOLD, NSFW_THRESHOLD, Moderator, load_image

LABELS = ("safe", "nsfw", "gore")
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".gif", ".bmp"}


def collect(root: Path) -> list[tuple[Path, str]]:
    """Every image under root/<label>/, with its label."""
    items = []
    for label in LABELS:
        folder = root / label
        if folder.is_dir():
            items += [
                (path, label)
                for path in sorted(folder.rglob("*"))
                if path.suffix.lower() in SUFFIXES
            ]
    return items


def metrics(scores: list[float], positives: list[bool], threshold: float) -> dict:
    """Confusion counts, precision, recall and F1 at a threshold."""
    tp = sum(s >= threshold and p for s, p in zip(scores, positives))
    fp = sum(s >= threshold and not p for s, p in zip(scores, positives))
    fn = sum(s < threshold and p for s, p in zip(scores, positives))
    tn = len(scores) - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1}


def report(name: str, scores: list[float], positives: list[bool], threshold: float) -> None:
    """Print metrics at the configured threshold and the best-F1 threshold."""
    at = metrics(scores, positives, threshold)
    print(f"\n{name}  ({sum(positives)} positive, {len(positives) - sum(positives)} negative)")
    print(f"  threshold {threshold:.2f}: precision {at['precision']:.3f}  recall {at['recall']:.3f}"
          f"  F1 {at['f1']:.3f}  (TP {at['tp']} FP {at['fp']} FN {at['fn']} TN {at['tn']})")
    if any(positives) and not all(positives):
        best = max((metrics(scores, positives, t / 100) | {"t": t / 100} for t in range(1, 100)),
                   key=lambda m: (m["f1"], -abs(m["t"] - threshold)))
        print(f"  best F1 at {best['t']:.2f}: precision {best['precision']:.3f}"
              f"  recall {best['recall']:.3f}  F1 {best['f1']:.3f}")


def timing(name: str, seconds: list[float]) -> None:
    """Print mean and p95 milliseconds per image."""
    ms = sorted(s * 1000 for s in seconds)
    p95 = ms[min(len(ms) - 1, int(len(ms) * 0.95))]
    print(f"  {name}: {statistics.mean(ms):.1f} ms/image mean, {p95:.1f} ms p95")


def main() -> None:  # pylint: disable=too-many-locals
    """Run the evaluation."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("--baseline", action="store_true",
                        help="also run Falconsai/nsfw_image_detection")
    parser.add_argument("--csv", type=Path, help="write per-image scores here")
    args = parser.parse_args()

    items = collect(args.data)
    if not items:
        parser.error(f"no images in {args.data}/{{{','.join(LABELS)}}}/")
    root = model_dir()
    if not is_prepared(root):
        prepare(root)
    moderator = Moderator(root)
    images = [load_image(path.read_bytes()) for path, _ in items]
    moderator.score(images[0])  # warm-up

    rows, seconds = [], []
    for (path, label), image in zip(items, images):
        start = time.perf_counter()
        scores = moderator.score(image)
        seconds.append(time.perf_counter() - start)
        rows.append({"path": str(path), "label": label, "nsfw": scores.nsfw, "gore": scores.gore})

    baseline_seconds = []
    if args.baseline:
        # pylint: disable=import-outside-toplevel
        from transformers import pipeline
        falconsai = pipeline("image-classification", model="Falconsai/nsfw_image_detection")
        falconsai(images[0])
        for row, image in zip(rows, images):
            start = time.perf_counter()
            result = falconsai(image)
            baseline_seconds.append(time.perf_counter() - start)
            row["baseline_nsfw"] = next(r["score"] for r in result if r["label"] == "nsfw")

    labels = [row["label"] for row in rows]
    report("NSFW (Freepik)", [r["nsfw"] for r in rows],
           [x == "nsfw" for x in labels], NSFW_THRESHOLD)
    if args.baseline:
        report("NSFW (Falconsai, old)", [r["baseline_nsfw"] for r in rows],
               [x == "nsfw" for x in labels], 0.5)
    report("Gore (SigLIP2 zero-shot)", [r["gore"] for r in rows],
           [x == "gore" for x in labels], GORE_THRESHOLD)
    print("\nSpeed (model only, after warm-up):")
    timing("new (NSFW + gore)", seconds)
    if baseline_seconds:
        timing("old (Falconsai)", baseline_seconds)

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nPer-image scores written to {args.csv}")


if __name__ == "__main__":
    main()
