"""Build P-009: how long each program took on each workload, and how that compares with the fastest one.

Descriptive and chosen after the results were known. A time is the geometric mean over the successful timed
rounds of D-002, without model loading and warm-up; load_s is the geometric mean loading time, kept apart.
"Best" is the faster of a program's default and tuned configuration.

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
        best = min(time, key=time.get)
        # in how many rounds the program's run was the fastest of the workload, either configuration counting
        won = sum(min((r for r in mine if r["round"] == i), key=lambda r: r["run_s"])["engine"] == engine for i in range(1, 6))
        found.append({"task": task, "name": PROGRAMS[engine], "run_s_default": round(time["default"], 1), "run_s_tuned": round(time["tuned"], 1),
                      "best": best, "best_s": round(time[best], 1), "times_fastest": time[best], "rounds_won": won,
                      "load_s": round(gmean([r["load_s"] for r in runs[best]]), 1),
                      "rounds_default": len(runs["default"]), "rounds_tuned": len(runs["tuned"]), "workload": workload, "program": engine})
    fastest = min(r["times_fastest"] for r in found)
    for r in found:
        r["times_fastest"] = round(r["times_fastest"] / fastest, 2)
    table += sorted(found, key=lambda r: r["best_s"])
write("P-009", table)
