"""Build the checks asked for by the review of the paper on H-001. All of them were chosen after the results
were known, so they are exploratory: the frozen rule and its outcome are P-001.

P-005  the gap under other readings, P-006  output quality by program, P-007  how much of each search space
the tuning trials covered, P-008  the diagnosis runs of the two failures (D-003).

Usage: uv run --with pyyaml==6.* --with scipy==1.* python -B tools/analysis/checks.py
"""
import csv, json, math

import yaml
from scipy.stats import t as student

from gaps import PROGRAMS, TASKS, T, gap, limit, margin, outcome, root, rows, write

FIRST = {**margin, "vlm_accuracy": 0.01}  # the image-understanding margin of measurement before version 5


def extreme_pair(n, programs):
    """A t quantile for choosing the widest of all program pairs: 0.05 shared over the pairs (Bonferroni)."""
    return student.ppf(1 - 0.025 / math.comb(programs, 2), n - 1)


CHECKS = [
    ("rule", "As the frozen rule reads it", TASKS, {}),
    ("first-margin", "Quality margin of 1 point, as first set", ["vlm"], {"margins": FIRST}),
    ("without-failed", "Without the program that failed runs", ["asr", "vlm"], {}),
    ("job-time", "Job time in place of output rate", ["text", "vlm"], {"speed": lambda r: 1 / r["run_s"]}),
    ("extreme-pair", "Interval widened for picking the extreme pair", TASKS, {"quantile": extreme_pair}),
    ("extreme-pair-without-failed", "Widened, without the program that failed runs", ["asr", "vlm"], {"quantile": extreme_pair}),
]
table = []
for check, label, workloads, args in CHECKS:
    for workload in workloads:
        extra = dict(args)
        if check.endswith("without-failed"):
            extra["without"] = sorted({r["engine"] for r in rows if r["workload"] == workload and not r["ok"]})
        both = {c: gap(workload, c, **extra) for c in ("default", "tuned")}
        for g in both.values():
            if "quantile" in args and g["rounds"] < 3:  # one degree of freedom: the widened interval says nothing
                g["low"] = g["high"] = ""
        row = {"task": TASKS[workload], "check": label}
        for c, g in both.items():
            row.update({f"gap_{c}{s}": "" if g[k] == "" else round(g[k], 4) for s, k in (("", "gap"), ("_low", "low"), ("_high", "high"))})
        missing = any(g["low"] == "" for g in both.values())
        row.update({"outcome": "undecided" if missing else outcome(both["default"], both["tuned"]), "workload": workload, "id": check})
        table.append(row)
        print(workload, check, row["outcome"], " ".join(f"{g['gap']:.0%} [{g['low'] or 0:.0%}, {g['high'] or 0:.0%}] {g['fastest']}/{g['slowest']}" for g in both.values()))
write("P-005", table)

METRIC = {"text": "Accuracy", "asr": "Word error rate", "vlm": "Accuracy", "image": "CLIP score"}


def within(workload, value, reference, margins):
    if workload == "image":
        return value >= margins["image_clip_ratio"] * reference - 1e-9
    name = {"text": "text_accuracy", "asr": "asr_wer", "vlm": "vlm_accuracy"}[workload]
    return (value - reference if workload == "asr" else reference - value) <= margins[name] + 1e-9


quality = []
for workload, task in TASKS.items():
    mine = [r for r in rows if r["workload"] == workload and r["ok"]]
    mean = {k: sum(v) / len(v) for k in {(r["engine"], r["config"]) for r in mine}
            for v in [[r["quality"] for r in mine if (r["engine"], r["config"]) == k]]}
    defaults = [q for (_, c), q in mean.items() if c == "default"]
    reference = mean[("diffusers", "default")] if workload == "image" else (min if workload == "asr" else max)(defaults)
    for engine in sorted({e for e, _ in mean}):
        row = {"task": task, "name": PROGRAMS[engine], "metric": METRIC[workload]}
        for c in ("default", "tuned"):
            row[f"quality_{c}"] = round(mean[(engine, c)], 4)
        assert all(within(workload, mean[(engine, c)], reference, margin) for c in ("default", "tuned"))  # the rule leaves none out
        out = [c for c in ("default", "tuned") if not within(workload, mean[(engine, c)], reference, FIRST)]
        row["left_out_first"] = " and ".join(out) if out else "none"
        row.update({"workload": workload, "program": engine})
        quality.append(row)
write("P-006", quality)

space = yaml.safe_load((root / "rules/tuning-space.yaml").read_text())
space = space["params"] if "text" not in space else space
space = next(v for v in [space, *space.values()] if isinstance(v, dict) and {"text", "asr", "image", "vlm"} <= set(v))
trials = [json.loads(line) for line in (root / "data/D-001/raw/trials.jsonl").read_text().splitlines()]
listed = list(csv.DictReader(open(root / "data/D-001/derived/trials.csv")))
cover = []
for workload, task in TASKS.items():
    for engine, settings in sorted(space[workload].items()):
        mine = [r for r in listed if r["workload"] == workload and r["program"] == engine]
        cover.append({"task": task, "name": PROGRAMS[engine], "possible": math.prod(len(v) for v in settings.values()),
                      "drawn": len({r["settings"] for r in mine}), "trials": len(mine),
                      "failed": sum(r["failed"] == "true" for r in mine), "workload": workload, "program": engine})
write("P-007", cover)

runs = [json.loads(line) for line in (root / "data/D-003/raw/runs.jsonl").read_text().splitlines()]
diag = []
for program, cap in sorted({(r["program"], r["cap"]) for r in runs}, key=lambda k: (k[0] != "sglang", k[1])):
    mine = [r for r in runs if (r["program"], r["cap"]) == (program, cap)]
    good = [r["run_s"] for r in mine if r["ok"]]
    diag.append({"name": PROGRAMS[program], "in_flight": "all at once" if cap == 0 else f"at most {cap}", "runs": len(mine),
                 "failed": len(mine) - len(good), "run_s_low": round(min(good), 1), "run_s_high": round(max(good), 1),
                 "program": program, "cap": cap})
write("P-008", diag)
