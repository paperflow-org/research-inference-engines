"""Add what the job knows about a trial to its result file and print one line.

Usage: record.py RESULT ENGINE WORKLOAD TRIAL SETTINGS SECONDS PEAK_MIB JOB NODE CODE VERSIONS_FILE
EXTRA in the environment, a JSON object, adds fields.
"""
import json, os, sys

res, engine, load, n, settings, took, peak, job, node, code, versions = sys.argv[1:]
with open(versions) as f:
    version_list = " ".join(f.read().split())
meta = {"engine": engine, "workload": load, "trial_number": int(n), "settings": json.loads(settings),
        "elapsed_s": int(took), "peak_memory_mib": int(peak), "job": job, "node": node, "driver": os.environ.get("DRIVER"), "code": code, "versions": version_list, **json.loads(os.environ.get("EXTRA") or "{}")}
with open(res) as f:
    data = {**meta, **json.load(f)}
with open(res, "w") as f:
    json.dump(data, f)
line = {k: data[k] for k in ("ok", "run_s", "load_s", "warmup_s", "error") if k in data}
print("==", res.rsplit("/", 1)[1][:-5], settings, f"{took}s peak_MiB={peak}", json.dumps(line)[:300])
