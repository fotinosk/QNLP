"""Task C9: does a bigger CP quad-tree help on CLEVR?

WHY THIS IS NOT ALREADY ANSWERED
--------------------------------
Every classical arm in C1-C6 was capacity-matched to the quantum model as an
UPPER BOUND: `tune_classical` rejects any config above the quantum parameter
count, which on 16x16 with four heads is a few hundred parameters. So "the
classical tree does not do better" has only ever been measured inside that
budget. This lifts the budget to ~1100 parameters and asks whether the ceiling
was the architecture or the cap.

The tree TOPOLOGY is unchanged -- 16 patches -> 4 level-1 nodes -> 1 root, the
same `ClassicalTTNClassifier` used everywhere else. Only `bond_dim` (the width
of each internal bond) and `rank` (the CP rank of each node) grow. No new model
class, per this package's standing rule.

WHY THREE SHAPES AND NOT ONE
----------------------------
~1100 parameters can be spent on wider bonds or on higher CP rank, and those are
different claims about where the capacity needs to go. Reporting one shape would
confound "more parameters" with "more parameters spent this particular way":

    bond=2  rank=16 -> 1253   capacity in the CP rank, quantum-faithful bond
    bond=4  rank=8  ->  899   balanced
    bond=8  rank=8  -> 1247   capacity in the bond width

bond_dim=2 is the structurally faithful analogue of the quantum tree's one
surviving qubit per bond, so the bond=2 arm is the one that stays comparable to
the quantum results; the wider-bond arms are classical-only.

Baselines printed alongside: the per-head majority-class floor (the rate an
accuracy must actually clear, since CLEVR attributes are not balanced) and
chance.

Run:
  conda run -n qnlp python -m qnlp.image_tower.classification.clevr.run_c9_bigger_tree \
      --tasks objects relations --img-size 16 --seeds 0 1 2 3 4
"""

import argparse

import numpy as np

from qnlp.image_tower.classification.clevr import clevr_common as cc
from qnlp.image_tower.classification.quantum import phase15_common as pc
from qnlp.image_tower.classification.quantum.run_r4_classical_control import ClassicalTTNClassifier

PATCH_FOR = {16: 4, 32: 8, 64: 16}

# (bond_dim, rank) -- see the docstring for why three shapes rather than one.
SHAPES = [(2, 16), (4, 8), (8, 8)]


def run_task(task, img_size, seeds, epochs, lrs, shapes):
    heads = cc.TASK_HEADS[task]
    ps = PATCH_FOR[img_size]
    floors = cc.majority_baselines(task=task, img_size=img_size, seed=seeds[0])
    print(f"\n=== C9 bigger tree | task={task} | {img_size}x{img_size} | seeds={seeds} ===", flush=True)
    print("majority-class floors: " + ", ".join(f"{h}={v:.1f}%" for h, v in floors.items()), flush=True)

    out = []
    for bd, rank in shapes:
        make = lambda bd=bd, rank=rank: ClassicalTTNClassifier(  # noqa: E731
            rank=rank, bond_dim=bd, img_size=img_size, patch_size=ps, n_classes=heads
        )
        n_params = sum(p.numel() for p in make().parameters())
        name = f"ttn_bond{bd}_rank{rank}"
        print(f"\n{name}: {n_params} params", flush=True)

        # Short lr search on the first seed only, then the full multi-seed run at
        # the winner -- the same shape of budget run_c3 gives its classical arms.
        best_lr, best = lrs[0], -1.0
        for lr in lrs:
            c, _ = cc.train_run_multihead(make, seed=seeds[0], task=task, img_size=img_size, lr=lr, epochs=10)
            m = float(np.mean([np.mean(c[h][-pc.SCORE_LAST_K :]) for h in heads]))
            print(f"  tune lr={lr}: mean over heads {m:.1f}%", flush=True)
            if m > best:
                best_lr, best = lr, m
        print(f"  chosen lr={best_lr}", flush=True)

        per_head = {h: [] for h in heads}
        for s in seeds:
            c, _ = cc.train_run_multihead(make, seed=s, task=task, img_size=img_size, lr=best_lr, epochs=epochs)
            for h in heads:
                per_head[h].append(c[h])

        scores = {}
        for h in heads:
            arr = np.asarray(per_head[h])
            sc = arr[:, -pc.SCORE_LAST_K :].mean(axis=1)
            scores[h] = (float(sc.mean()), float(sc.std(ddof=1)) if len(seeds) > 1 else 0.0)
            print(
                f"  {h:<10} {scores[h][0]:5.1f}% +/- {scores[h][1]:4.1f}  "
                f"(floor {floors[h]:.1f}%, chance {cc.chance_rate(heads[h]):.1f}%)",
                flush=True,
            )
        out.append({"arm": name, "bond_dim": bd, "rank": rank, "params": n_params, "lr": best_lr, "heads": scores})
    return {"task": task, "img_size": img_size, "floors": floors, "arms": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["objects", "relations"], choices=sorted(cc.TASK_HEADS))
    ap.add_argument("--img-size", type=int, nargs="+", default=[16], choices=sorted(PATCH_FOR))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    ap.add_argument("--epochs", type=int, default=cc.CLEVR_PROTOCOL["epochs"])
    ap.add_argument("--lrs", type=float, nargs="+", default=[0.03, 0.01, 0.003])
    ap.add_argument("--out", default="c9_bigger_tree")
    args = ap.parse_args()

    results = [run_task(t, s, args.seeds, args.epochs, args.lrs, SHAPES) for s in args.img_size for t in args.tasks]
    pc.save({"results": results, "seeds": args.seeds, "shapes": SHAPES}, f"{args.out}.json")


if __name__ == "__main__":
    main()
