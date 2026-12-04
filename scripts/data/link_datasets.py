"""Build one view of every dataset on this VM: <datasets_view>/<name> -> the Drive folder that holds it.

The datasets are spread over 4 Drive accounts (docs/step2_data_access.md). Colab mounts only "My Drive", so another
account's datasets/ folder is visible through a shortcut named datasets_<account>. This script scans configs/paths/colab.yaml's
datasets_dirs in order and links each dataset name once (first hit wins), so code always reads /content/datasets/<name>.

Usage: python scripts/data/link_datasets.py [--config configs/paths/colab.yaml]
"""
import argparse
import glob
import os
from pathlib import Path


def load_yaml_list(path: str) -> dict:
    """Tiny reader for the flat config (avoids a PyYAML dependency on fresh VMs)."""
    cfg, key = {}, None
    for line in open(path):
        line = line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line.startswith("  - ") and key:
            cfg.setdefault(key, []).append(line[4:].strip())
        elif ":" in line and not line.startswith(" "):
            key, _, val = line.partition(":")
            key, val = key.strip(), val.strip()
            if val:
                cfg[key] = val
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[2] / "configs/paths/colab.yaml"))
    a = ap.parse_args()
    cfg = load_yaml_list(a.config)
    view = Path(cfg["datasets_view"])
    view.mkdir(parents=True, exist_ok=True)
    linked = {}
    roots = [Path(r) for pat in cfg["datasets_dirs"] for r in sorted(glob.glob(pat))]
    for root in roots:
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir()):
            if d.name.startswith((".", "_")) or not d.is_dir() or d.name in linked:
                continue
            link = view / d.name
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(d, link)
            linked[d.name] = root
    for name, root in sorted(linked.items()):
        print(f"{name:32s} <- {root}")


if __name__ == "__main__":
    main()
