"""Build P-001 (throughput gap per workload) and P-002 (count of outcomes) as rules/measurement.yaml says, and
P-003 (each program's throughput, for context; not part of the rule).

Usage: python3 tools/analysis/gaps.py   (from anywhere; reads data/D-002 and writes products/P-00*/data.csv)

The rule does not say what a failed run does to a gap. Here a program's geometric mean is over its successful
rounds, and the ratio is taken in the rounds where both the fastest and the slowest succeeded. The interval
uses that number of rounds and the rule's t_quantile. The script also prints two checks that are not part of
the rule: the t quantile for the rounds actually used, and the gaps without the programs that failed.
"""
import csv, json, math
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[2]
params = yaml.safe_load((root / "rules/measurement.yaml").read_text())["params"]
margin, limit, T = params["quality_margin"], params["gap_threshold"], params["t_quantile"]
T_FOR = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}
rows = [json.loads(line) for line in (root / "data/D-002/raw/rounds.jsonl").read_text().splitlines()]


def gmean(values):
    return math.exp(sum(map(math.log, values)) / len(values))


def comparable(workload, quality, margins=margin):
    """The configurations, (program, config), whose mean quality is within the margin of the reference."""
    if workload == "image":
        ref = quality[("diffusers", "default")]
        return {k for k, q in quality.items() if q >= margins["image_clip_ratio"] * ref - 1e-9}
    best = (min if workload == "asr" else max)(q for (_, config), q in quality.items() if config == "default")
    name = {"text": "text_accuracy", "asr": "asr_wer", "vlm": "vlm_accuracy"}[workload]
    return {k for k, q in quality.items() if (q - best if workload == "asr" else best - q) <= margins[name] + 1e-9}


def gap(workload, config, without=(), quantile=lambda n, programs: T, margins=margin, speed=lambda r: r["throughput"]):
    ok = [r for r in rows if r["workload"] == workload and r["ok"]]
    quality = {}
    for r in ok:
        quality.setdefault((r["engine"], r["config"]), []).append(r["quality"])
    keep = comparable(workload, {k: sum(v) / len(v) for k, v in quality.items()}, margins)
    throughput = {}
    for r in ok:
        if r["config"] == config and (r["engine"], config) in keep and r["engine"] not in without:
            throughput.setdefault(r["engine"], {})[r["round"]] = speed(r)
    if len(throughput) < 2:
        return None
    mean = {e: gmean(list(v.values())) for e, v in throughput.items()}
    fast, slow = max(mean, key=mean.get), min(mean, key=mean.get)
    logs = [math.log(throughput[fast][i] / throughput[slow][i]) for i in sorted(set(throughput[fast]) & set(throughput[slow]))]
    n = len(logs)
    if n < 2:
        return None
    centre = sum(logs) / n
    half = quantile(n, len(mean)) * math.sqrt(sum((x - centre) ** 2 for x in logs) / (n - 1) / n)
    return {"engines": len(mean), "fastest": fast, "slowest": slow, "rounds": n, "gap": math.expm1(centre),
            "low": math.expm1(centre - half), "high": math.expm1(centre + half)}


def outcome(default, tuned):
    if not default or not tuned:
        return "undecided"
    if default["low"] > limit and tuned["high"] <= limit:
        return "holds"
    if default["high"] <= limit or tuned["low"] > limit:
        return "fails"
    return "undecided"


TASKS = {"text": "Text", "asr": "Speech", "image": "Image generation", "vlm": "Image understanding"}
FIELDS = ["engines", "fastest", "slowest", "rounds", "gap", "low", "high"]
PROGRAMS = {"vllm": "vLLM", "sglang": "SGLang", "trtllm": "TensorRT-LLM", "lmdeploy": "LMDeploy", "max": "MAX",
            "vllm-omni": "vLLM-Omni", "diffusers": "diffusers", "faster-whisper": "faster-whisper"}
NAMES = {"engines": "engines_{}", "fastest": "fastest_{}", "slowest": "slowest_{}", "rounds": "rounds_{}",
         "gap": "gap_{}", "low": "gap_{}_low", "high": "gap_{}_high"}


def write(product, table):
    folder = root / "products" / product
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "data.csv", "w", newline="") as f:
        out = csv.DictWriter(f, list(table[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(table)



def build():
    table = []
    for workload in ("text", "asr", "image", "vlm"):
        default, tuned = gap(workload, "default"), gap(workload, "tuned")
        row = {"workload": workload, "task": TASKS[workload]}
        for config, g in (("default", default), ("tuned", tuned)):
            for k in FIELDS:
                value = g[k] if g else ""
                row[NAMES[k].format(config)] = round(value, 4) if isinstance(value, float) else value
        row["outcome"] = outcome(default, tuned)
        table.append(row)
        print(workload, row["outcome"])
        strict = [gap(workload, c, quantile=lambda n, programs: T_FOR[n]) for c in ("default", "tuned")]
        print("  t for the rounds used:", outcome(*strict), " ".join(f"[{g['low']:.0%}, {g['high']:.0%}]" for g in strict))
        failed = sorted({r["engine"] for r in rows if r["workload"] == workload and not r["ok"]})
        rest = [gap(workload, c, without=failed) if failed else None for c in ("default", "tuned")]
        row["left_out"] = ", ".join(failed)
        for config, g in zip(("default", "tuned"), rest):
            for k, name in (("gap", "rest_{}"), ("low", "rest_{}_low"), ("high", "rest_{}_high")):
                row[name.format(config)] = round(g[k], 4) if g else ""
        if failed:
            print(f"  without {', '.join(failed)}:", outcome(*rest),
                  " ".join(f"{g['gap']:.0%} [{g['low']:.0%}, {g['high']:.0%}] {g['fastest']}/{g['slowest']}" for g in rest))
    write("P-001", table)
    count = {o: sum(r["outcome"] == o for r in table) for o in ("holds", "fails", "undecided")}
    write("P-002", [{"scope": "all", "holding": count["holds"], "failing": count["fails"], "undecided": count["undecided"]}])

    per = []
    for workload in TASKS:
        mine = [r for r in rows if r["workload"] == workload]
        speed = {}
        for r in mine:
            if r["ok"]:
                speed.setdefault((r["engine"], r["config"]), []).append(r["throughput"])
        best = {c: max(gmean(v) for (_, config), v in speed.items() if config == c) for c in ("default", "tuned")}
        for engine in sorted({r["engine"] for r in mine}):
            row = {"workload": workload, "program": engine, "task": TASKS[workload], "name": PROGRAMS[engine],
                   "unit": next(r["work_unit"] for r in mine if r["ok"]) + " per second"}
            for c in ("default", "tuned"):
                v = speed[(engine, c)]
                row.update({f"rounds_{c}": len(v), f"throughput_{c}": round(gmean(v), 3), f"share_{c}": round(gmean(v) / best[c], 4)})
            row["failed_runs"] = sum(r["engine"] == engine and not r["ok"] for r in mine)
            per.append(row)
    write("P-003", [{k: row[k] for k in ["task", "name", "share_default", "share_tuned", "throughput_default", "throughput_tuned", "unit", "rounds_default", "rounds_tuned", "failed_runs", "workload", "program"]} for row in per])

    # P-004: what ran, so a reader of the report or a paper does not have to open the data
    listed = {r["trial_id"]: r for r in csv.DictReader(open(root / "data/D-002/derived/rounds.csv"))}
    ran = []
    for workload in TASKS:
        for engine in sorted({r["engine"] for r in rows if r["workload"] == workload}):
            mine = [r for r in rows if r["workload"] == workload and r["engine"] == engine]
            first = listed[mine[0]["trial_id"]]
            model, _, _ = first["model"].partition("@")
            ran.append({"task": TASKS[workload], "name": PROGRAMS[engine], "version": first["version"], "model": model,
                        "precision": first["precision"], "inputs": next(r["n"] for r in mine if r["ok"]),
                        "workload": workload, "program": engine})
    write("P-004", ran)


if __name__ == "__main__":
    build()
