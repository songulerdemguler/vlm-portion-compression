"""Sample lists and ground truth of FPB and OmniFood8K.

Both datasets are exposed through items(dataset, split), a list of dicts with an opaque id, the image
path, the ground-truth mass and nutrients (NaN where the dataset has none), the food group and, for
FPB, the portion level. Opaque ids keep the food name and the portion level out of the run records.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from functools import lru_cache

from common import STUDY_DIR

DATA = STUDY_DIR / "data"
FPB_DIR = DATA / "fpb" / "FPB_Dataset" / "RGB" / "test"
LEVEL = {"small": 0.5, "average": 1.0, "big": 1.5}
NAN = float("nan")


def _opaque(prefix: str, name: str) -> str:
    """Identifier that does not reveal the file name."""
    return f"{prefix}_{hashlib.sha1(name.encode()).hexdigest()[:10]}"


@lru_cache(maxsize=1)
def fpb_all() -> list[dict]:
    """FPB test images with one labelled food item of known weight."""
    names_file = DATA / "fpb_label_names.json"
    names = (
        json.loads(names_file.read_text())
        if names_file.exists()
        else sorted(p.name for p in (FPB_DIR / "labels").glob("*.txt"))
    )
    img_list = DATA / "fpb_image_names.txt"
    imgs = set(img_list.read_text().split()) if img_list.exists() else None
    out = []
    for n in names:
        if imgs is not None and n[:-4] + ".jpg" not in imgs:
            continue
        m = re.match(r"(.+?)_(small|average|big)_(.+)\.txt$", n)
        lab = FPB_DIR / "labels" / n
        if not m or not lab.exists():
            continue
        rows = [r.split() for r in lab.read_text().strip().splitlines() if r.strip()]
        if not rows:
            continue
        cls_ids = [int(r[0]) for r in rows]
        w = [float(r[5]) if len(r) > 5 else -1.0 for r in rows]
        ok = all(x > 0 for x in w) and len(set(cls_ids)) == len(cls_ids)
        stem = n[:-4]
        out.append(
            {
                "id": _opaque("fpb", stem),
                "file": stem + ".jpg",
                "path": FPB_DIR / "images" / (stem + ".jpg"),
                "group": m.group(1),
                "level": m.group(2),
                "level_ratio": LEVEL[m.group(2)],
                "n_items": len(rows),
                "valid": ok,
                "gt_mass_g": sum(w) if ok else NAN,
                "gt_kcal": NAN,
                "gt_fat_g": NAN,
                "gt_carb_g": NAN,
                "gt_protein_g": NAN,
            }
        )
    return out


def fpb_sample(n_per_cell: int = 3, seed: int = 20261022) -> list[dict]:
    """Up to n images per food and portion level, drawn with a fixed seed. Only foods that have all
    three portion levels are kept.
    """
    rng = random.Random(seed)
    cells: dict[tuple, list] = {}
    for it in fpb_all():
        if it["valid"]:
            cells.setdefault((it["group"], it["level"]), []).append(it)
    full = {g for (g, _l) in cells if all((g, lv) in cells for lv in LEVEL)}
    out = []
    for (g, lv), its in sorted(cells.items()):
        if g in full:
            its = sorted(its, key=lambda x: x["id"])
            out += rng.sample(its, min(n_per_cell, len(its)))
    return sorted(out, key=lambda x: x["id"])


OMNI_DIR = DATA / "omnifood8k"
OMNI_ZIP = OMNI_DIR / "0-OminiFood8k.zip"
OMNI_CAM = "camera_1"
KJ_PER_KCAL = 4.184


@lru_cache(maxsize=1)
def omni_table():
    """OmniFood8K label table with energy converted to kcal and implausible rows removed."""
    import pandas as pd

    csv = OMNI_DIR / "8k-result.csv"
    x = pd.read_csv(csv)
    x = x[x["ID"].notna()].copy()
    x["ID"] = x["ID"].astype(int)
    x["kcal"] = x["Total Energy"] / KJ_PER_KCAL
    x = x[(x["Total Weight"] > 0) & (x["kcal"] / x["Total Weight"] <= 9.0)]
    ing_cols = [c for c in x.columns if str(c).startswith("Ingredient")]
    x["group"] = x[ing_cols].apply(
        lambda r: "|".join(
            str(int(v)) if isinstance(v, (int, float)) and v == v else str(v) for v in r if v == v
        ),
        axis=1,
    )
    x["n_comp"] = x[ing_cols].notna().sum(axis=1)
    return x.set_index("ID")


def _omni_split(name: str) -> list[int]:
    """Dish ids of an OmniFood8K split file."""
    import zipfile

    z = zipfile.ZipFile(OMNI_ZIP)
    rows = z.read(f"0-OminiFood8k/{name}").decode().splitlines()
    return [int(float(r.split()[0])) for r in rows if r.strip()]


def omni_items(split: str, n: int, seed: int) -> list[dict]:
    """Fixed-seed sample of an OmniFood8K split."""
    t = omni_table()
    ids = [
        i
        for i in _omni_split("test_new333.txt" if split == "test" else "train_new333.txt")
        if i in t.index
    ]
    rng = random.Random(seed)
    ids = sorted(rng.sample(ids, min(n, len(ids))))
    out = []
    for i in ids:
        r = t.loc[i]
        out.append(
            {
                "id": f"omni_{i}",
                "path": OMNI_DIR / "img" / f"{i}_{OMNI_CAM}.jpg",
                "group": r["group"],
                "level": None,
                "n_items": int(r["n_comp"]),
                "valid": True,
                "gt_kcal": float(r["kcal"]),
                "gt_mass_g": float(r["Total Weight"]),
                "gt_fat_g": float(r["Total Fat"]),
                "gt_carb_g": float(r["Total Carbohydrates"]),
                "gt_protein_g": float(r["Total Protein"]),
            }
        )
    return out


DATASETS = {
    "fpb": {"test": lambda: fpb_sample(), "calib": lambda: []},
    "omni": {
        "test": lambda: omni_items("test", 400, 20261023),
        "calib": lambda: omni_items("train", 300, 20261024),
    },
}


def items(dataset: str, split: str = "test") -> list[dict]:
    """Samples of a dataset ('fpb' or 'omni') and split ('test' or 'calib')."""
    return DATASETS[dataset][split]()


def by_id(dataset: str) -> dict[str, dict]:
    """Samples of a dataset keyed by id."""
    return {it["id"]: it for sp in ("test", "calib") for it in items(dataset, sp)}
