#!/usr/bin/env python3
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

status = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("JOB_STATUS", "running")
cfg = yaml.safe_load(Path("shard.yaml").read_text(encoding="utf-8"))
model = cfg["model_name"]
base = Path("training/output") / model

n_train = int(cfg["training"]["n_samples"])
n_val = int(cfg["training"]["n_samples_val"])


def is_latin(text: str) -> bool:
    return any("a" <= ch.lower() <= "z" for ch in text)


neg = cfg.get("negative_phrases", [])
cyr = [p for p in neg if not is_latin(p)]
latin = [p for p in neg if is_latin(p)]
has_secondary = bool(cfg.get("voices", {}).get("secondary", {}).get("models"))

neg_train = n_train // 2
neg_val = n_val // 2
extra_train = max(1, neg_train // 4) if (latin and has_secondary) else 0
extra_val = max(1, neg_val // 4) if (latin and has_secondary) else 0

if cyr or (latin and has_secondary):
    target = n_train + n_val + neg_train + extra_train + neg_val + extra_val
else:
    target = n_train + n_val

count = sum(1 for _ in base.rglob("*.wav")) if base.exists() else 0
percent = round(min(100.0, (count / target * 100.0) if target else 0.0), 1)

data = {
    "shard": os.environ.get("SHARD_ID", "?"),
    "repo": os.environ.get("GITHUB_REPOSITORY", ""),
    "model": model,
    "generated": count,
    "target": target,
    "percent": percent,
    "status": status,
    "run_url": os.environ.get("RUN_URL", ""),
    "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
Path("progress.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(data, ensure_ascii=False))
