from pathlib import Path
import yaml


def load_config(path="config.yaml"):
    with open(Path(path)) as f:
        cfg = yaml.safe_load(f)
    if cfg["reference_county"] not in cfg["counties"]:
        raise ValueError("reference_county must be one of counties")
    return cfg
