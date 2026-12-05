"""Downloads the Nutrition5k overhead depth images of the test and calibration dishes."""

import concurrent.futures as cf

import requests

from common import DATA_DIR, available_test_dishes, calib_dishes, cfg

BASE = cfg()["dataset"]["base_url"] + "/imagery/realsense_overhead"


def one(d):
    """Downloads the depth image of one dish."""
    dest = DATA_DIR / "overhead" / d / "depth_raw.png"
    if dest.exists() and dest.stat().st_size > 0:
        return "var"
    for k in range(4):
        try:
            r = requests.get(f"{BASE}/{d}/depth_raw.png", timeout=60)
            if r.status_code == 404:
                return "yok"
            r.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(r.content)
            return "ok"
        except Exception:
            continue
    return "hata"


if __name__ == "__main__":
    ids = available_test_dishes() + [d for d in calib_dishes()]
    stats = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for r in ex.map(one, ids):
            stats[r] = stats.get(r, 0) + 1
    print(len(ids), stats)
