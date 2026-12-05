"""Downloads the Nutrition5k metadata, split files and overhead RGB images.

Usage: python3 download_nutrition5k.py [--calib]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
import urllib.parse

import requests

from common import DATA_DIR, cfg


def _get(url: str, dest=None, tries: int = 4):
    """Downloads a file unless it already exists."""
    for k in range(tries):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            data = r.content
            if dest is not None:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            return data
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2**k)


def overhead_dish_ids() -> set[str]:
    """Dishes that have an overhead folder in the bucket."""
    api = cfg()["dataset"]["list_api"]
    prefix = "nutrition5k_dataset/imagery/realsense_overhead/"
    ids, token = set(), None
    while True:
        q = {"prefix": prefix, "delimiter": "/", "maxResults": "1000"}
        if token:
            q["pageToken"] = token
        d = json.loads(_get(api + "?" + urllib.parse.urlencode(q)))
        for p in d.get("prefixes", []):
            ids.add(p.rstrip("/").rsplit("/", 1)[-1])
        token = d.get("nextPageToken")
        if not token:
            return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--calib", action="store_true", help="calibration sample only (training split)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    base = cfg()["dataset"]["base_url"]

    for rel in (
        "metadata/dish_metadata_cafe1.csv",
        "metadata/dish_metadata_cafe2.csv",
        "metadata/ingredients_metadata.csv",
        "dish_ids/splits/rgb_train_ids.txt",
        "dish_ids/splits/rgb_test_ids.txt",
        "dish_ids/splits/depth_train_ids.txt",
        "dish_ids/splits/depth_test_ids.txt",
    ):
        dest = DATA_DIR / rel.replace("dish_ids/", "")
        if not dest.exists():
            _get(f"{base}/{rel}", dest)
    print("metadata and split files downloaded")

    overhead = overhead_dish_ids()
    wanted = set((DATA_DIR / "splits" / cfg()["dataset"]["split"]).read_text().split())
    if args.all:
        wanted |= set((DATA_DIR / "splits" / "rgb_train_ids.txt").read_text().split())
    if args.calib:
        from common import calib_dishes

        wanted = set(calib_dishes())
    todo = sorted(wanted & overhead)
    print(f"split={len(wanted)}, with overhead image={len(todo)} (overhead total {len(overhead)})")

    img = cfg()["dataset"]["image"]

    def one(d: str) -> str:
        """Downloads the image of one dish."""
        dest = DATA_DIR / "overhead" / d / img
        if dest.exists() and dest.stat().st_size > 0:
            return "var"
        try:
            _get(f"{base}/imagery/realsense_overhead/{d}/{img}", dest)
            return "ok"
        except Exception as e:
            return f"hata:{type(e).__name__}"

    stats: dict[str, int] = {}
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(one, todo), 1):
            stats[r] = stats.get(r, 0) + 1
            if i % 100 == 0:
                print(f"  {i}/{len(todo)} {stats}")
    print("done:", stats)
    (DATA_DIR / "DOWNLOAD_MANIFEST.json").write_text(
        json.dumps(
            {
                "downloaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "split": cfg()["dataset"]["split"],
                "n_split": len(wanted),
                "n_with_overhead": len(todo),
                "stats": stats,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
