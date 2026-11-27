"""Precompute FIML tensors with config-aware, atomic caching."""
import argparse
import os
from pathlib import Path
import yaml

from data.abcd_loader import ABCDDataConfig, ABCDRealDataset, _preprocess_cache_path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=os.environ.get("DATA_PATH"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/config.yaml")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.smoke_test:
        path = ROOT / "tests/real_format.csv"
        cfg["abcd_data"].update(max_time=6, max_miss_frac=0.9)
    elif args.data_path:
        path = Path(args.data_path)
    else:
        parser.error("--data-path is required (or set DATA_PATH or use --smoke-test)")
    settings = ABCDDataConfig(**{k: v for k, v in cfg["abcd_data"].items()
                                if k in ABCDDataConfig.__dataclass_fields__})
    settings.graph_method = "none"
    ABCDRealDataset(str(path), config=settings)
    print(f"Preprocessing cache ready: {_preprocess_cache_path(str(path), settings)}")


if __name__ == "__main__":
    main()
