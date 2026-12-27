"""Write plan.tsv: for every workload and round, each program's default and tuned configuration in a shuffled order.

Usage: python3 plan.py text=N asr=N image=N vlm=N, the number of measured inputs prepare.py reported. The tuned
configurations come from D-001 by rules/measurement.yaml (comparable_quality, tuning) and are printed. The
seconds a run needs are estimated from its tuning trial and only decide whether a job starts it.
"""
import json, random, sys
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[3]
params = yaml.safe_load((root / "rules/measurement.yaml").read_text())["params"]
margin = params["quality_margin"]
trials = [json.loads(line) for line in (root / "data/D-001/raw/trials.jsonl").read_text().splitlines()]
measured = {k: int(v) for k, v in (a.split("=") for a in sys.argv[1:])}
TUNED_ON = {"text": 500, "asr": 500, "image": 64, "vlm": 137}


def comparable(workload, quality, reference):
    if workload == "image":
        return quality >= margin["image_clip_ratio"] * reference - 1e-9
    worse = quality - reference if workload == "asr" else reference - quality
    return worse <= margin[{"text": "text_accuracy", "asr": "asr_wer", "vlm": "vlm_accuracy"}[workload]] + 1e-9


lines = []
for workload in ("text", "asr", "image", "vlm"):
    mine = [t for t in trials if t["workload"] == workload]
    defaults = {t["engine"]: t for t in mine if t["trial_number"] == 1 and t["ok"]}
    if workload == "image":
        reference = defaults["diffusers"]["quality"]
    else:
        reference = (min if workload == "asr" else max)(t["quality"] for t in defaults.values())
    configs = []
    for engine in sorted({t["engine"] for t in mine}):
        tuned = max((t for t in mine if t["engine"] == engine and t["ok"] and comparable(workload, t["quality"], reference)),
                    key=lambda t: t["throughput"])
        print(f"{workload:6}{engine:15}tuned = trial {tuned['trial_number']:2}  {tuned['throughput']:9.2f}  quality {tuned['quality']:.4f}"
              f"  default comparable: {comparable(workload, defaults[engine]['quality'], reference)}  {json.dumps(tuned['settings'])}")
        for config, t in (("default", defaults[engine]), ("tuned", tuned)):
            need = t["elapsed_s"] + t["run_s"] * (measured[workload] / TUNED_ON[workload] - 1) + 150
            configs.append((engine, config, int(need), t["trial_number"], json.dumps(t["settings"], separators=(",", ":"))))
    print(f"{workload}: about {sum(c[2] - 150 for c in configs) / 60:.0f} min of runs per round, reference quality {reference}")
    for r in range(1, params["rounds"] + 1):
        order = configs[:]
        random.Random(r).shuffle(order)
        lines += ["\t".join(map(str, (workload, r, *c))) for c in order]
(Path(__file__).parent / "plan.tsv").write_text("".join(line + "\n" for line in lines))
print(len(lines), "runs")
