"""Create fixed train/val/test splits (150/25/25). Run once, commit, never change.
Run: python src/data/make_splits.py --data data"""
import argparse
import random
from pathlib import Path

from parse_labels import list_sequences

SEED = 42
N_VAL, N_TEST = 25, 25
# Labels end 57 frames before the video does (Day 1 check). Keep out of val/test
# until verified; it stays in train, using only frames <= its last labeled frame.
TRAIN_ONLY = {"MultiUAV-260"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="configs")
    ap.add_argument("--force", action="store_true", help="overwrite existing split files")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    files = {k: out / f"split_{k}.txt" for k in ("train", "val", "test")}
    if any(f.exists() for f in files.values()) and not args.force:
        raise SystemExit("Split files already exist. They must never change. Use --force only if the team agrees.")

    seqs = list_sequences(args.data)
    pool = [s for s in seqs if s not in TRAIN_ONLY]
    random.Random(SEED).shuffle(pool)

    test = sorted(pool[:N_TEST])
    val = sorted(pool[N_TEST:N_TEST + N_VAL])
    train = sorted(pool[N_TEST + N_VAL:] + [s for s in seqs if s in TRAIN_ONLY])

    # sanity checks
    assert len(set(train) | set(val) | set(test)) == len(seqs) == len(train) + len(val) + len(test)
    assert not (set(train) & set(val)) and not (set(train) & set(test)) and not (set(val) & set(test))
    assert len(val) == N_VAL and len(test) == N_TEST

    for name, items in (("train", train), ("val", val), ("test", test)):
        files[name].write_text("\n".join(items) + "\n")
        print(f"{name}: {len(items)} sequences -> {files[name]}")


if __name__ == "__main__":
    main()