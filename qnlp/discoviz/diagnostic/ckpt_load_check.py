"""
Does loading a ContrastiveVLM checkpoint actually restore the text tower?

`EinsumModel` overrides `load_state_dict` to restore `symbols_list`/`sizes_list`
and rebuild its `ParameterList` in the checkpoint's symbol order. But callers do
`contrastive_vlm.load_state_dict(...)`, and PyTorch's default recursion loads
child tensors by key *without* invoking a child's overridden `load_state_dict`.
If the locally-collected symbol order differs from the checkpoint's, every word
tensor lands on the wrong symbol -- shapes still match, so `strict=True` stays
silent, and the model scores at chance.

Prints, for one checkpoint:
  1. whether the state dict carries symbols_list / sizes_list and under what key
  2. whether the rebuilt model's symbol order equals the checkpoint's
  3. whether a known symbol's tensor actually equals the checkpoint's tensor

Usage:
    python -m qnlp.discoviz.diagnostic.ckpt_load_check <checkpoint> [--task aro]
"""

import sys

import torch

from qnlp.discoviz.diagnostic.image_ablation import build_model_and_datasets


def main() -> None:
    ckpt_path = sys.argv[1]
    task = sys.argv[3] if len(sys.argv) > 3 else "aro"

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw["model_state_dict"]
    print("--- checkpoint keys of interest ---")
    for k in sd:
        if "symbols_list" in k or "sizes_list" in k:
            print(f"  {k}: {type(sd[k])} len={len(sd[k])}")
    weight_keys = [k for k in sd if k.startswith("text_model.weights.")]
    print(f"  text_model.weights.* : {len(weight_keys)} tensors")

    model, _, _, meta = build_model_and_datasets(task, ckpt_path)
    print(f"\n--- rebuilt model ---\n  symbols={meta['n_symbols']}")

    ck_syms = sd.get("symbols_list") or sd.get("text_model.symbols_list")
    if ck_syms is None:
        print("  checkpoint carries NO symbols_list -> order cannot be restored at all")
    else:
        live = list(model.text_model.symbols)
        same = list(ck_syms) == live
        print(f"  symbol order identical to checkpoint: {same}")
        if not same:
            first = next((i for i, (a, b) in enumerate(zip(ck_syms, live)) if a != b), None)
            print(f"  first divergence at index {first}: checkpoint={ck_syms[first]!r} live={live[first]!r}")

    # Does weight 0 in the live model equal weight 0 in the checkpoint?
    if weight_keys:
        live_w = model.text_model.weights[0].detach().cpu()
        ck_w = sd["text_model.weights.0"].cpu()
        if live_w.shape == ck_w.shape:
            print(f"  weights[0] matches checkpoint: {torch.allclose(live_w, ck_w)}")
        else:
            print(f"  weights[0] SHAPE differs: live={tuple(live_w.shape)} ckpt={tuple(ck_w.shape)}")

    n_zero = sum(1 for p in model.text_model.weights if float(p.abs().sum()) == 0.0)
    print(f"  all-zero text tensors: {n_zero}/{len(model.text_model.weights)}")

    # --- image side: the text tower is fine, so check every image parameter and
    # buffer against the checkpoint. The B1 feature map registers _pixel_mean /
    # _pixel_std buffers; if those do not round-trip the tower de-normalises
    # wrongly and emits a near-constant embedding (image cosine 0.9999), which
    # is chance accuracy even with perfect text weights.
    print("\n--- image tower ---")
    live_img = dict(model.image_model.named_parameters())
    live_buf = dict(model.image_model.named_buffers())
    mism_p, mism_b, missing = [], [], []
    for name, tensor in list(live_img.items()):
        key = f"image_model.{name}"
        if key not in sd:
            missing.append(key)
        elif not torch.allclose(tensor.detach().cpu(), sd[key].cpu()):
            mism_p.append(name)
    for name, tensor in list(live_buf.items()):
        key = f"image_model.{name}"
        if key not in sd:
            missing.append(key + " (buffer)")
        elif not torch.allclose(tensor.detach().cpu().float(), sd[key].cpu().float()):
            mism_b.append(name)
    print(f"  params checked={len(live_img)} mismatched={len(mism_p)} {mism_p[:5]}")
    print(f"  buffers checked={len(live_buf)} mismatched={len(mism_b)} {mism_b[:5]}")
    print(f"  keys absent from checkpoint: {missing[:6] or 'none'}")
    for n in ("_pixel_mean", "_pixel_std"):
        if n in live_buf:
            k = f"image_model.{n}"
            live_v = live_buf[n].flatten()[:3].tolist()
            ck_v = sd[k].flatten()[:3].tolist() if k in sd else "ABSENT"
            print(f"  {n}: live={[round(x, 4) for x in live_v]} ckpt={ck_v}")


if __name__ == "__main__":
    main()
