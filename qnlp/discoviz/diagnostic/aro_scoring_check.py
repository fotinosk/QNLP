"""
One-off: does the ablation's model rebuild reproduce the training run's own ARO
number? The Wave B run reported attribution 74.75 / relation 60.00 on
aro_test.parquet, while `image_ablation.py`'s `real` arm scored 51.31 on the same
file with the same transform and the same cosine comparison.

Same data + same scoring + different answer means the difference is in how the
model is reconstructed. This script builds the model exactly the way
`image_ablation.py` does, then scores it with the project's own `evaluate_aro`.

  - evaluate_aro ~= 68 overall  -> the rebuild is fine, the ablation's scoring loop is wrong
  - evaluate_aro ~= 51 overall  -> the rebuild is wrong, and every ablation number is suspect

Usage:
    python -m qnlp.discoviz.diagnostic.aro_scoring_check <checkpoint>
"""

import sys

from qnlp.constants import constants
from qnlp.discoviz.diagnostic.image_ablation import build_model_and_datasets
from qnlp.scripts.coco_multi_caption.evaluate import evaluate_aro
from qnlp.utils.torch_utils import get_device


def main() -> None:
    ckpt = sys.argv[1]
    model, _, device, meta = build_model_and_datasets("aro", ckpt)

    print("\n--- model as the ablation rebuilt it ---")
    print(
        f"  symbols={meta['n_symbols']} text_params={meta['text_params']} "
        f"image_params={meta['image_params']} nlc={meta['non_linear_contractions']}"
    )
    print(f"  image_backbone={meta['image_backbone']} text_backbone={meta['text_backbone']} epoch={meta['epoch']}")

    test_parquet = constants.datasets_path / "aro_test.parquet"
    res = evaluate_aro(model, get_device(), 128, parquet=test_parquet)
    print("\n--- scored with the project's own evaluate_aro, on aro_test.parquet ---")
    for task, d in res.items():
        print(
            f"  {task:14s} n={d['n']:6d} acc={d['hard_neg_acc'] * 100:6.2f} "
            f"true_cos={d['true_cos']:.4f} false_cos={d['false_cos']:.4f}"
        )
    print("\n  run reported: attribution 74.75 / relation 60.00")
    print("  ablation real arm:        51.31 overall")


if __name__ == "__main__":
    main()
