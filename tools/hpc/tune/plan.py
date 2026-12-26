"""Write plan.tsv: every tuning trial of the study, one line each.

Trial 1 is the default configuration; the others are drawn from rules/tuning-space.yaml with the seed and
trial count of rules/measurement.yaml. Each program and workload has its own stream, so the draws of one
do not depend on which others exist.
"""
import json, random
from pathlib import Path

import yaml

here = Path(__file__).resolve().parent
rules = here.parents[2] / "rules"
space = yaml.safe_load((rules / "tuning-space.yaml").read_text())["params"]
measure = yaml.safe_load((rules / "measurement.yaml").read_text())["params"]


def redrawn(engine, workload, s):
    # tuning-space, definitions.redrawn
    return (engine, workload) == ("trtllm", "image") and s.get("attention_backend") == "FLASHINFER" \
        and s.get("cuda_graph") is True and s.get("batch_size", "default") != "default"


rows = []
for workload, programs in space.items():
    for engine, params in programs.items():
        rng = random.Random(f"{measure['seed']}:{workload}:{engine}")
        rows.append((1, engine, workload, {}))
        for trial in range(2, measure["tuning_trials"] + 1):
            while True:
                s = {name: rng.choice(values) for name, values in params.items()}
                if not redrawn(engine, workload, s):
                    break
            rows.append((trial, engine, workload, {k: v for k, v in s.items() if v != "default"}))
rows.sort(key=lambda r: (r[0], r[1], r[2]))
(here / "plan.tsv").write_text("".join(
    f"{engine}\t{workload}\t{trial}\t{json.dumps(s, separators=(',', ':'))}\n" for trial, engine, workload, s in rows))
print(len(rows), "trials")
