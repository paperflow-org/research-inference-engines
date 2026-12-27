"""Write D-002 from the run summary the cluster jobs leave.

Usage: python3 collect.py trials.jsonl   (fetched from $WORK/rounds/trials.jsonl)
Writes data/D-002/raw/rounds.jsonl and data/D-002/derived/rounds.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tune"))
import collect as c

COLUMNS = ["trial_id", "program", "version", "model", "precision", "workload", "round", "config", "order", "trial",
           "settings", "failed", "error", "throughput", "work", "work_unit", "run_s", "quality", "quality_metric",
           "peak_memory_mib", "node", "driver", "job", "code"]
c.write(sys.argv[1], c.data.parent / "D-002", "rounds", COLUMNS)
