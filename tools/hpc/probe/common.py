"""Shared by the run_*.py probes: inputs, timing, checks and the result file."""
import base64, io, json, os, re, sys, time, traceback
from pathlib import Path

WORK = Path(os.environ["WORK"]); OUT = Path(os.environ["OUT"])
IN = Path(os.environ.get("INPUTS") or WORK / "probe-inputs")
MODELS = {"text": "Qwen3-8B", "asr": "whisper-large-v3-turbo", "image": "FLUX.2-klein-4B", "vlm": "Qwen3-VL-8B-Instruct"}
# Common length limit (prompt plus output) for text and image understanding; 0 keeps each program's default.
MAX_LEN = int(os.environ.get("MAX_LEN") or 0)
WHISPER_PROMPT = "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"


def model(workload):
    return str(WORK / "models" / MODELS[workload])


def inputs(workload):
    return json.loads((IN / f"{workload}.json").read_text())


def audio():
    import numpy as np
    data = np.load(IN / "asr.npz")
    return [data[r["key"]] for r in inputs("asr")]


def data_url(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def wer(refs, hyps):
    norm = lambda s: re.sub(r"[^a-z0-9' ]", " ", s.lower()).split()
    errors = words = 0
    for r, h in zip(refs, hyps):
        r, h = norm(r), norm(h)
        row = list(range(len(h) + 1))
        for i, rw in enumerate(r, 1):
            prev, row[0] = row[0], i
            for j, hw in enumerate(h, 1):
                prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (rw != hw))
        errors += row[-1]; words += len(r)
    return errors / words


def check(workload, outputs):
    """A sanity check that the program really ran the model; not a study measurement."""
    rows = inputs(workload) if workload != "image" else None
    if workload in ("text", "vlm"):
        ok = sum(r["answer"].lower() in o.lower() for r, o in zip(rows, outputs))
        return {"correct": ok, "of": len(rows), "sample": outputs[0][:120]}
    if workload == "asr":
        return {"wer": round(wer([r["ref"] for r in rows], outputs), 4), "of": len(rows), "sample": outputs[0][:120]}
    from PIL import Image, ImageStat
    sizes, spread = [], []
    for o in outputs:
        im = o if hasattr(o, "convert") else Image.open(o)
        sizes.append(im.size); spread.append(round(max(ImageStat.Stat(im.convert("RGB")).stddev), 1))
    if outputs and hasattr(outputs[0], "save"):
        outputs[0].save(OUT / f"sample-{os.environ['ENGINE']}.png")
    return {"images": len(outputs), "size": sizes[0] if sizes else None, "min_stddev": min(spread) if spread else None}


class Probe:
    """p = Probe(); with p.phase('load'): ...; p.done(workload, outputs, settings)"""

    def __init__(self):
        self.times = {}

    def phase(self, name):
        probe = self

        class _T:
            def __enter__(self):
                self.t = time.time()

            def __exit__(self, *a):
                probe.times[name + "_s"] = round(time.time() - self.t, 2)

        return _T()

    def done(self, workload, outputs, settings):
        r = {"ok": True, "settings": settings, "max_len": MAX_LEN, **self.times, "check": check(workload, outputs)}
        Path(os.environ["RESULT"]).write_text(json.dumps(r))
        print("RESULT", json.dumps(r), flush=True)


def main(table):
    """table: {workload: function(attempt)}; argv: workload attempt."""
    workload, attempt = sys.argv[1], int(sys.argv[2])
    try:
        table[workload](attempt)
    except BaseException as e:
        traceback.print_exc()
        Path(os.environ["RESULT"]).write_text(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"[:600]}))
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)  # some engines leave threads or worker processes that block a normal exit
