"""Write smoke.tsv: configurations in which every value of rules/tuning-space.yaml appears at least once.

Configuration 0 is the default. Configuration i sets every parameter to its i-th other value, where it has one.
"""
import json
from pathlib import Path

import yaml

here = Path(__file__).resolve().parent
space = yaml.safe_load((here.parents[2] / "rules/tuning-space.yaml").read_text())["params"]
rows = []
for workload, programs in space.items():
    for engine, params in programs.items():
        for i in range(max(len(v) for v in params.values())):
            settings = {k: v[i] for k, v in params.items() if 0 < i < len(v)}
            if workload == "asr" and engine == "faster-whisper" and i:
                settings["mode"] = "batched"  # batch_size only counts in batched mode
            rows.append(f"{engine}\t{workload}\t{i}\t{json.dumps(settings, separators=(',', ':'))}")
(here / "smoke.tsv").write_text("\n".join(rows) + "\n")
print(len(rows), "configurations")
