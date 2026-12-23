from pathlib import Path
from typing import Any, Callable

import orjson
import polars as pl
import torch
import torchvision.io
from lambeq.backend.symbol import Symbol
from torch.utils.data import Dataset


class VLMDataset(Dataset):
    """
    Generic Vision-Language Dataset backed by an enriched parquet file.

    Loads all non-image data into RAM at init. Images are read from disk
    per __getitem__. No LMDB access at runtime.

    Args:
        parquet_path: Path to the enriched parquet produced by create_dataset
            or create_train_val_test_datasets.
        image_columns: Columns containing absolute image paths. Each is loaded
            as an image tensor in __getitem__.
        compiled_columns: List of (diagram_col, symbols_col, output_key) triples.
            In __getitem__, diagram and deserialized symbols are bundled into a
            (diagram_str, [Symbol, ...]) tuple under output_key, matching the
            interface expected by the tensor network models.
        image_transform: Optional transform applied to each loaded image tensor.

    Example — single caption (COCO style):
        VLMDataset(path, compiled_columns=[("diagram", "symbols", "caption")])
        # __getitem__ returns: {image, caption: (diagram, symbols), sample_id, ...}

    Example — contrastive pair (ARO style):
        VLMDataset(
            path,
            compiled_columns=[
                ("true_diagram", "true_symbols", "true_caption"),
                ("false_diagram", "false_symbols", "false_caption"),
            ],
        )
        # __getitem__ returns: {image, true_caption: (...), false_caption: (...), sample_id}
    """

    def __init__(
        self,
        parquet_path: str | Path,
        image_columns: list[str] | None = None,
        compiled_columns: list[tuple] | None = None,
        image_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        use_non_linear_contractions: bool = False,
        return_image_paths: bool = False,
    ):
        self.df = pl.read_parquet(parquet_path)
        self.image_columns = image_columns or ["local_image_path"]
        self.compiled_columns = compiled_columns or [("diagram", "symbols", "caption")]
        self.image_transform = image_transform
        self.use_non_linear_contractions = use_non_linear_contractions
        self.return_image_paths = return_image_paths

        # compiled_columns entries are (diagram_col, symbols_col, output_key) or, for
        # non-linear contractions, (diagram_col, symbols_col, output_key, path_col).
        if use_non_linear_contractions:
            missing = [spec for spec in self.compiled_columns if len(spec) not in (2, 4)]
            if missing:
                raise ValueError(
                    "use_non_linear_contractions=True requires a 4th path-column entry in each "
                    f"compiled_columns spec; got {missing}. Recreate the dataset with compute_contraction_paths=True."
                )

        # Columns consumed by compiled_columns — excluded from the raw dict output
        self._compiled_raw_cols = {col for spec in self.compiled_columns for col in spec[:2]}
        self._compiled_raw_cols |= {spec[3] for spec in self.compiled_columns if len(spec) > 3}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.row(idx, named=True)

        result: dict[str, Any] = {}

        # Load images (or return raw paths when return_image_paths=True)
        for col in self.image_columns:
            if self.return_image_paths:
                result[col] = row[col]
            else:
                img = torchvision.io.read_image(row[col], mode=torchvision.io.ImageReadMode.RGB).float().div(255.0)
                if self.image_transform is not None:
                    img = self.image_transform(img)
                result[col] = img

        # Bundle compiled (diagram, symbols[, path]) tuples, or (2-tuple form)
        # pass a raw column through verbatim under a renamed key -- used by
        # docs/plans/paper_experiments_plan.md's M3 (frozen CLIP text has no diagram/
        # symbols at all, just the raw caption string).
        for spec in self.compiled_columns:
            if len(spec) == 2:
                raw_col, output_key = spec
                result[output_key] = row[raw_col]
                continue
            diag_col, sym_col, output_key = spec[0], spec[1], spec[2]
            diagram = row[diag_col]
            symbols = _deserialize_symbols(row[sym_col])
            if self.use_non_linear_contractions:
                raw_path = row[spec[3]]
                path = [tuple(step) for step in orjson.loads(raw_path)] if raw_path else None
                result[output_key] = (diagram, symbols, path)
            else:
                result[output_key] = (diagram, symbols)

        # Pass through all remaining columns
        for col, val in row.items():
            if col not in self.image_columns and col not in self._compiled_raw_cols:
                result[col] = val

        return result


def _deserialize_symbols(raw: str | list | None) -> list[Symbol]:
    """Deserialize symbols stored as [sym_dict, size] pairs or plain sym_dicts."""
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = orjson.loads(raw)
    result = []
    for entry in raw:
        if isinstance(entry, dict):
            result.append(Symbol(**entry))
        elif isinstance(entry, (list, tuple)) and entry and isinstance(entry[0], dict):
            # stored as [sym_dict, size_tuple] — strip the size
            result.append(Symbol(**entry[0]))
        else:
            result.append(entry)
    return result


def collect_symbol_sizes(
    datasets: list["VLMDataset"],
    symbol_cols: list[str],
    remap: dict[int, int] | None = None,
) -> tuple[list[Symbol], list[tuple]]:
    """
    Collect unique (Symbol, size) pairs from pre-loaded dataset DataFrames.
    Reads from the stored [sym_dict, size] format without loading any images.
    Raises ValueError if a symbol appears with conflicting sizes.

    Args:
        remap: Optional mapping of compiled dimension values to new values, e.g.
            {512: 256, 10: 20} to change embedding_dim and bond_dim without
            recompiling. Each dimension in every size tuple is replaced if it
            appears as a key in the map.
    """
    seen: dict[Symbol, tuple] = {}
    for ds in datasets:
        for col in symbol_cols:
            if col not in ds.df.columns:
                continue
            for raw in ds.df[col].to_list():
                if raw is None:
                    continue
                entries = orjson.loads(raw) if isinstance(raw, str) else raw
                for entry in entries:
                    if not (isinstance(entry, (list, tuple)) and entry and isinstance(entry[0], dict)):
                        continue
                    sym = Symbol(**entry[0])
                    size = tuple(entry[1]) if isinstance(entry[1], list) else entry[1]
                    if sym in seen and seen[sym] != size:
                        raise ValueError(f"Symbol {sym} has conflicting sizes: {seen[sym]} vs {size}")
                    seen[sym] = size

    if remap:
        seen = {sym: tuple(remap.get(d, d) for d in size) for sym, size in seen.items()}

    return list(seen.keys()), list(seen.values())
