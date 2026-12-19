#!/usr/bin/env python3
"""Regenerate every GSM8K question set used in the APT-LX experiments from its seed,
check it against manifest.jsonl, and print the set map with pairwise overlaps.

Usage:  python3 verify_sets.py
Requires: Python 3.8+. No network, no models, no packages.

The manifest stores, for each question used in each experiment, the split, the row
index, the SHA-256 of the question text and the gold answer. Anyone can download
openai/gsm8k (main) and confirm the hashes; this script confirms the seeds reproduce
the same row indices.
"""
import hashlib
import json
import os
import random
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "manifest.jsonl")


def build_sets():
    """Exactly the sampling code used by the run scripts (run.py, run3.py ... run10_*.py)."""
    rng = random.Random

    # Exp 2 calibration: seed 555 over the 7473-row train split, first 20 of the first 60.
    train20 = rng(555).sample(range(7473), 60)[:20]

    # Exp 2 test: seed 20261205 over the 1319-row test split. [0:30] = Exp 2 test,
    # [30:60] = Exp 3. The first 60 are the exclusion set every later run reuses.
    draw_20261205 = rng(20261205).sample(range(1319), 100)
    exp2_test = draw_20261205[:30]
    exp3 = draw_20261205[30:60]
    used = set(draw_20261205[:60])

    # Exp 4 (also used by Exp 7, 8, 9): seed 20261206 over the test rows not in `used`.
    pool = [i for i in range(1319) if i not in used]
    exp4 = rng(20261206).sample(pool, 100)

    # Exp 5: seed 20261207, first 15 of a 60-row draw that avoids `used` only.
    exp5 = [i for i in rng(20261207).sample(range(1319), 60) if i not in used][:15]

    # Exp 6: seed 20261208, first 50 of a 120-row draw that avoids `used` only.
    exp6 = [i for i in rng(20261208).sample(range(1319), 120) if i not in used][:50]

    # Exp 10: seed 20261209, avoids `used` and the Exp 4 set.
    pool10 = [i for i in range(1319) if i not in used and i not in set(exp4)]
    exp10 = rng(20261209).sample(pool10, 100)

    return {
        "Exp2_cascade_calibration": ("train", train20),
        "Exp2_cascade_test": ("test", exp2_test),
        "Exp3_prompt_n30": ("test", exp3),
        "Exp4_Exp7_Exp8_Exp9_set": ("test", exp4),
        "Exp5_speculative": ("test", exp5),
        "Exp6_voting": ("test", exp6),
        "Exp10_replication": ("test", exp10),
    }


def main():
    sets = build_sets()
    manifest = {}
    with open(MANIFEST) as fh:
        for line in fh:
            row = json.loads(line)
            manifest.setdefault(row["experiment"], set()).add((row["split"], row["index"]))

    ok = True
    print("Set map (seeds regenerate these exact rows):")
    for name, (split, idx) in sets.items():
        got = {(split, i) for i in idx}
        want = manifest.get(name, set())
        status = "MATCH" if got == want else "MISMATCH"
        if got != want:
            ok = False
        print(f"  {name:26s} {split:5s} n={len(idx):3d}  {status}")

    print("\nPairwise overlaps (same split only; an overlap of 0 means the sets share no question):")
    names = list(sets)
    for a, b in combinations(names, 2):
        sa, ia = sets[a]
        sb, ib = sets[b]
        if sa != sb:
            print(f"  {a} vs {b}: different splits, not comparable")
            continue
        shared = set(ia) & set(ib)
        print(f"  {a:26s} & {b:26s} = {len(shared)}")

    print("\nTotal distinct test questions used across all experiments:",
          len(set().union(*[set(i) for s, i in sets.values() if s == "test"])))
    print("All sets match the manifest." if ok else "MANIFEST MISMATCH - do not trust the manifest.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
