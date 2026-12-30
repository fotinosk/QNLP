"""Score one local checkpoint on test rows split by overlap with training (SVO),
or with the real image replaced by a blank one (ARO). Env selects the towers, as in run.sh.
usage: audit_eval.py {svo|aro} CHECKPOINT"""

import hashlib
import sys

import polars as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from qnlp.constants import constants
from qnlp.discoviz.models.clip_text_model import build_text_model, caption_compiled_columns
from qnlp.discoviz.models.image_model import build_image_model, image_model_hyperparams
from qnlp.domain.datasets.dataloader import vlm_collate_fn
from qnlp.domain.datasets.dataset import VLMDataset, collect_symbol_sizes
from qnlp.domain.models.vlm.contrastive_vlm import ContrastiveVLM

bench, ckpt = sys.argv[1], sys.argv[2]
dev = torch.device("mps")
D = constants.datasets_path
size = image_model_hyperparams.image_size
tf = transforms.Compose(
    [transforms.Resize((size, size)), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
)
if bench == "svo":
    files = [D / f"svo_{s}_probes_e1_refdata.parquet" for s in ["train", "val", "test"]]
    cols = [caption_compiled_columns("diagram", "symbols", "processed_text", "caption")]
    imgs, symcols = ["true_local_image_path", "false_local_image_path"], ["symbols"]
else:
    files = [D / f"aro_{s}_raw.parquet" for s in ["train", "val", "test"]]
    cols = [
        caption_compiled_columns(f"{p}_diagram", f"{p}_symbols", f"{p}_processed_text", f"{p}_caption", f"{p}_path")
        for p in ["true", "false"]
    ]
    imgs, symcols = ["local_image_path"], ["true_symbols", "false_symbols"]
ds = [VLMDataset(f, image_columns=imgs, compiled_columns=cols, image_transform=tf) for f in files]
symbols, sizes = collect_symbol_sizes(ds, symcols, remap={constants.embedding_dim: 512, constants.bond_dim: 10})
model = ContrastiveVLM(
    build_text_model(512, symbols, sizes, non_linear_contractions=False, use_weight_norm=True),
    build_image_model(512),
    embedding_dim=512,
    use_projection_head=(bench == "aro"),
)
model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"])
model.to(dev).eval()
loader = DataLoader(ds[2], batch_size=64, shuffle=False, collate_fn=vlm_collate_fn)

with torch.no_grad():
    if bench == "svo":
        ok = []
        for b in loader:
            a = model(b["true_local_image_path"].to(dev), b["caption"])
            f = model(b["false_local_image_path"].to(dev), b["caption"])
            p = F.cosine_similarity(a["true_caption_embeddings"], a["image_embeddings"])
            n = F.cosine_similarity(f["true_caption_embeddings"], f["image_embeddings"])
            ok += (p > n).cpu().tolist()
        h = {}
        md5 = lambda x: h.setdefault(x, hashlib.md5(open(x, "rb").read()).hexdigest())
        tr, te = pl.read_parquet(files[0]), pl.read_parquet(files[2])
        seen = {md5(x) for x in tr["true_local_image_path"]} | {md5(x) for x in tr["false_local_image_path"]}
        seen_pos = {md5(x) for x in tr["true_local_image_path"]}
        pairs = {(c.lower(), md5(x)) for c, x in zip(tr["processed_text"], tr["true_local_image_path"])}
        rows = list(zip(te["processed_text"], te["true_local_image_path"], te["false_local_image_path"]))
        groups = {
            "all": [True for _ in rows],
            "(caption, positive image) in train": [(c.lower(), md5(t)) in pairs for c, t, f in rows],
            "that pair not in train": [(c.lower(), md5(t)) not in pairs for c, t, f in rows],
            "neither image anywhere in train": [md5(t) not in seen and md5(f) not in seen for c, t, f in rows],
            "positive image not a train positive": [md5(t) not in seen_pos for c, t, f in rows],
        }
        for k, m in groups.items():
            v = [o for o, keep in zip(ok, m) if keep]
            print(f"RESULT {k:40s} n={len(v):5d} acc={100 * sum(v) / len(v):.2f}")
    else:
        real, blank = [], []
        for b in loader:
            im = b["local_image_path"].to(dev)
            for store, x in [(real, im), (blank, torch.zeros_like(im))]:
                o = model(x, b["true_caption"], b["false_caption"])
                p = F.cosine_similarity(o["true_caption_embeddings"], o["image_embeddings"])
                n = F.cosine_similarity(o["false_caption_embeddings"], o["image_embeddings"])
                store += (p > n).cpu().tolist()
        task = (
            dict(
                pl.read_parquet(constants.atlases_path / "aro" / "data_manifest.parquet")
                .select("sample_id", "task")
                .iter_rows()
            )
            if "task" in pl.read_parquet_schema(constants.atlases_path / "aro" / "data_manifest.parquet")
            else None
        )
        acc_real, acc_blank = (100 * sum(v) / len(v) for v in (real, blank))
        same = 100 * sum(a == b for a, b in zip(real, blank)) / len(real)
        print(
            f"RESULT real image acc={acc_real:.2f} | blank image acc={acc_blank:.2f} "
            f"| same decision on {same:.1f}% of rows"
        )
