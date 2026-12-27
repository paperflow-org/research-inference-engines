"""Write D-001 from the trial summary the cluster jobs leave.

Usage: python3 collect.py trials.jsonl   (fetched from $WORK/tune/trials.jsonl)
Writes data/D-001/raw/trials.jsonl (as fetched, sorted) and data/D-001/derived/trials.csv.
"""
import csv, json, re, sys
from pathlib import Path

data = Path(__file__).resolve().parents[3] / "data/D-001"
probe = Path(__file__).resolve().parents[1] / "probe"
IMAGES = dict(line.split() for line in (probe / "images.txt").read_text().splitlines() if line.strip())
REVISIONS = {repo.split("/")[-1]: f"{repo}@{rev}" for repo, rev in
             (line.split() for line in (probe / "models.txt").read_text().splitlines() if line.strip())}
MODEL = {"text": "Qwen3-8B", "asr": "whisper-large-v3-turbo", "image": "FLUX.2-klein-4B", "vlm": "Qwen3-VL-8B-Instruct"}
PRECISION = {"text": "bfloat16", "asr": "float16", "image": "bfloat16", "vlm": "bfloat16"}  # batch-settings
PACKAGE = {"vllm": "vllm", "sglang": "sglang", "trtllm": "tensorrt[_-]llm", "lmdeploy": "lmdeploy", "max": "max",
           "vllm-omni": "vllm-omni", "diffusers": "diffusers", "faster-whisper": "faster-whisper"}
COLUMNS = ["trial_id", "program", "version", "model", "precision", "workload", "trial", "settings", "failed", "error", "throughput",
           "work", "work_unit", "run_s", "quality", "quality_metric", "peak_memory_mib", "node", "driver", "job", "code"]


def version(engine, listed):
    found = re.search(rf"(?<![\w-]){PACKAGE[engine]}(?:==| )\s*([\w.+]+)", listed, re.IGNORECASE)
    # the pip list of the MAX image leaves MAX itself out, so its version is the tag of the pinned image
    return found.group(1) if found else IMAGES[engine].rsplit(":", 1)[1]



def table_row(r):
    return {**r, "program": r["engine"], "model": REVISIONS[MODEL[r["workload"]]], "precision": PRECISION[r["workload"]],
            "version": version(r["engine"], r["versions"]), "trial": r["trial_number"],
            "settings": json.dumps(r["settings"], separators=(",", ":")), "failed": "false" if r["ok"] else "true"}


def write(summary, folder, stem, columns):
    """raw/<stem>.jsonl (as fetched, sorted) and derived/<stem>.csv."""
    rows = sorted((json.loads(line) for line in Path(summary).read_text().splitlines() if line),
                  key=lambda r: r["trial_id"])
    (folder / "raw").mkdir(exist_ok=True)
    (folder / "derived").mkdir(exist_ok=True)
    (folder / f"raw/{stem}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with open(folder / f"derived/{stem}.csv", "w", newline="") as f:
        out = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
        out.writeheader()
        out.writerows(table_row(r) for r in rows)
    print(len(rows), "rows,", sum(not r["ok"] for r in rows), "failed,",
          sum(r["ok"] and "throughput" not in r for r in rows), "not scored")


if __name__ == "__main__":
    write(sys.argv[1], data, "trials", COLUMNS)
