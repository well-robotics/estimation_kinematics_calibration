r"""
Imports the G1's mocap takes (configs/g1_takes.yaml) into datasets/g1_<bag>_take<i>/: one scripts/import_bag.py --takes
per bag, run in the bag venv (build/bagenv), several bags at a time, each bag's output in build/imports/<bag>.log:

    python scripts/import_takes.py [--archive path/to/Dataset_beyondmimic.zip] [--bags arma0 wn5 ...] [--jobs 4]

A bag whose takes' directories exist is refused, as a store is written once: delete them to import again. It prints, per
take, whether its truth was kept, its still window and the skill's start.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BAGENV = REPO / "build" / "bagenv" / "bin" / "python"
PLAN = REPO / "configs" / "g1_takes.yaml"


def load_plan(path: Path = PLAN) -> dict:
    """
    Reads configs/g1_takes.yaml.
    """
    import yaml

    return yaml.safe_load(path.read_text())


def command(plan: dict, bag: str) -> list[str]:
    """
    The import of one bag's takes.
    """
    b = plan["bags"][bag]
    folder = b["bag"].rsplit("/", 1)[0]
    out = [str(BAGENV), str(REPO / "scripts" / "import_bag.py"), f"g1_{bag}", "--zip", plan["archive"],
           "--member", b["bag"]]
    if b["metadata"]:
        out += ["--metadata", b["metadata"]]
    return out + ["--takes", *[f"{folder}/global/{take}" for take in b["takes"]], "--robot", plan["robot"],
                  "--settings-of", plan["settings_of"], "--mocap-utc-offset-h", str(plan["mocap_utc_offset_h"])]


def takes_of(plan: dict, bag: str) -> list[str]:
    """
    The datasets one bag's import writes.
    """
    return [f"g1_{bag}_take{i}" for i in range(1, len(plan["bags"][bag]["takes"]) + 1)]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--archive", type=Path, default=None, help="path to Dataset_beyondmimic.zip (overrides config)")
    parser.add_argument("--bags", nargs="+", default=None, help="the bags of configs/g1_takes.yaml (default: all)")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    plan = load_plan()
    if args.archive is not None:
        plan["archive"] = str(args.archive.expanduser())
    bags = args.bags or list(plan["bags"])
    unknown = sorted(set(bags) - set(plan["bags"]))
    if unknown:
        raise SystemExit(f"no bags {unknown} in {PLAN.relative_to(REPO)}")
    there = [d for bag in bags for d in takes_of(plan, bag) if (REPO / "datasets" / d).exists()]
    if there:
        raise SystemExit(f"datasets {there} exist: a store is written once (delete them to import again)")
    if sha256_of(Path(plan["archive"])) != plan["archive_sha256"]:
        raise SystemExit(f"{plan['archive']} is not the archive configs/g1_takes.yaml records")
    logs = REPO / "build" / "imports"
    logs.mkdir(parents=True, exist_ok=True)

    def run(bag: str) -> tuple[str, int]:
        with open(logs / f"{bag}.log", "w") as log:
            return bag, subprocess.run(command(plan, bag), stdout=log, stderr=subprocess.STDOUT, cwd=REPO).returncode

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        codes = dict(pool.map(run, bags))
    for bag in bags:
        for name in takes_of(plan, bag):
            source = REPO / "datasets" / name / "dataset.yaml"
            print(f"{name:24s} {'imported' if source.exists() else 'FAILED'} ({plan['bags'][bag]['split']})")
    failed = [bag for bag, code in codes.items() if code]
    print("failed:", failed or "none", json.dumps({b: str(logs / f"{b}.log") for b in failed}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
