"""Paths, configuration, Nutrition5k ground truth and sample selection."""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

import yaml

EXP_DIR = Path(__file__).resolve().parent
STUDY_DIR = EXP_DIR.parent
DATA_DIR = STUDY_DIR / "data" / "nutrition5k"
RUNS_DIR = STUDY_DIR / "outputs"
TABLES_DIR = STUDY_DIR / "tables"
FIG_DIR = STUDY_DIR / "figures"


@lru_cache(maxsize=1)
def cfg() -> dict:
    """Contents of config.yaml."""
    with open(EXP_DIR / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_ground_truth() -> dict[str, dict]:
    """Nutrition5k dish metadata as {dish_id: {kcal, mass_g, fat_g, carb_g, protein_g, n_ingr, ingredients}}."""
    gt: dict[str, dict] = {}
    for name in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        p = DATA_DIR / "metadata" / name
        if not p.exists():
            continue
        with open(p, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row or not row[0].startswith("dish_"):
                    continue
                ingr = row[6:]
                gt[row[0]] = {
                    "kcal": float(row[1]),
                    "mass_g": float(row[2]),
                    "fat_g": float(row[3]),
                    "carb_g": float(row[4]),
                    "protein_g": float(row[5]),
                    "n_ingr": len(ingr) // 7,
                    "ingredients": [ingr[i + 1] for i in range(0, len(ingr) - 6, 7)],
                }
    return gt


def image_path(dish_id: str) -> Path:
    """Path of the overhead RGB image of a dish."""
    return DATA_DIR / "overhead" / dish_id / cfg()["dataset"]["image"]


def available_test_dishes() -> list[str]:
    """Dishes of the official test split that have an overhead image."""
    ids = (DATA_DIR / "splits" / cfg()["dataset"]["split"]).read_text().split()
    return sorted(d for d in ids if image_path(d).exists())


def calib_dishes() -> list[str]:
    """Calibration sample drawn from the training split with a fixed seed. It does not overlap the test split."""
    import random

    c = cfg()["calibration"]
    ids = sorted(
        set((DATA_DIR / "splits" / c["split"]).read_text().split()) - set(available_test_dishes())
    )
    return sorted(random.Random(int(c["seed"])).sample(ids, min(int(c["n_dishes"]), len(ids))))


def subset_dishes() -> list[str]:
    """Fixed-seed subset of the test split used for repeated runs and prompt experiments."""
    import random

    s = cfg()["subset"]
    ids = available_test_dishes()
    rng = random.Random(int(s["seed"]))
    return sorted(rng.sample(ids, min(int(s["n_dishes"]), len(ids))))


def prompt_var_ids(dataset: str) -> list[str]:
    """Images of the prompt-variant runs. They are a subset of the images of the main runs, so the
    comparison is paired.
    """
    pv = cfg()["prompt_variants"]
    if dataset == "nutrition5k":
        return subset_dishes()
    import random

    import xdata

    its = xdata.items(dataset, "test")
    if dataset == "fpb":
        cells: dict[tuple, list] = {}
        for it in sorted(its, key=lambda x: x["id"]):
            cells.setdefault((it["group"], it["level"]), []).append(it["id"])
        return sorted(i for v in cells.values() for i in v[: int(pv["fpb_per_cell"])])
    ids = sorted(it["id"] for it in its)
    return sorted(random.Random(int(pv["omni_seed"])).sample(ids, int(pv["omni_n"])))


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSON-lines file, or an empty list when the file is missing."""
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
