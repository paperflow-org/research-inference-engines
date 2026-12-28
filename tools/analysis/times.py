"""Build P-009: how long each program took on each workload, and how that compares with the fastest one.

Descriptive and chosen after the results were known. A time is the geometric mean over the successful timed
rounds of D-002, without model loading and warm-up; load_s is the geometric mean loading time, kept apart.
Default and tuned are each compared with the fastest program under the same setting.

Usage: python3 -B tools/analysis/times.py
"""
from gaps import PROGRAMS, TASKS, gmean, rows, write

table = []
for workload, task in TASKS.items():
    mine = [r for r in rows if r["workload"] == workload and r["ok"]]
    found = []
    for engine in sorted({r["engine"] for r in mine}):
        runs = {c: [r for r in mine if (r["engine"], r["config"]) == (engine, c)] for c in ("default", "tuned")}
        time = {c: gmean([r["run_s"] for r in v]) for c, v in runs.items()}
        row = {"task": task, "name": PROGRAMS[engine]}
        row.update({f"{c}_s": time[c] for c in ("default", "tuned")})
        # the search can end on the default itself, and then both columns time the same configuration
        row["search_picked"] = "default" if not runs["tuned"][0]["settings"] else "other settings"
        row["load_s"] = round(gmean([r["load_s"] for c in runs for r in runs[c]]), 1)
        won = [sum(min((r for r in mine if (r["round"], r["config"]) == (i, c)), key=lambda r: r["run_s"])["engine"] == engine for i in range(1, 6))
               for c in ("default", "tuned")]
        row.update({"rounds_fastest": f"{won[0]} and {won[1]}", "workload": workload, "program": engine})
        found.append(row)
    fastest = {c: min(r[f"{c}_s"] for r in found) for c in ("default", "tuned")}
    for r in sorted(found, key=lambda r: r["tuned_s"]):
        table.append({"task": r["task"], "name": r["name"],
                      "default_s": round(r["default_s"], 1), "default_times": round(r["default_s"] / fastest["default"], 2),
                      "tuned_s": round(r["tuned_s"], 1), "tuned_times": round(r["tuned_s"] / fastest["tuned"], 2),
                      **{k: r[k] for k in ("search_picked", "load_s", "rounds_fastest", "workload", "program")}})
write("P-009", table)
