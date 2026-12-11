"""Run the recorded model-evaluation protocol from any project directory."""
import argparse
import importlib
from pathlib import Path
import json

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["calibration", "dev", "timing"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    modules = {"calibration": "module5_calibration", "dev": "module8_v100_dev",
               "timing": "module8_v100_timing"}
    module = importlib.import_module(modules[args.phase])
    root = args.root.resolve()
    module.ROOT = root
    module.PILOT = root / "results/module4_rag_pilot_20261113_180155"
    # Make a previously built cache portable to the current project path.
    config_path = module.PILOT / "config.json"
    cfg = json.loads(config_path.read_text())
    for key in ("model", "retriever"):
        cfg[key]["local_path"] = str(root / "models" / cfg[key]["model"].split("/")[-1])
    config_path.write_text(json.dumps(cfg, indent=2))
    module.main()
