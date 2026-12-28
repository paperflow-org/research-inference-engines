"""A trial with a cap on the requests in flight, to see whether handing every input over at once causes a failure.

Usage and environment as trial/trial.py, plus CAP: most requests in flight (0: all at once, as trial.py does).
Also prints how often this node's listen queues overflowed during the run. Diagnosis only, not data.
"""
import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trial"))
import trial

CAP = int(os.environ.get("CAP") or 0)


def listen_counters():
    names, values = [line.split() for line in Path("/proc/net/netstat").read_text().splitlines() if line.startswith("TcpExt:")]
    table = dict(zip(names[1:], map(int, values[1:])))
    return {k: table[k] for k in ("ListenOverflows", "ListenDrops")}


if CAP:
    every = trial.every
    trial.every = lambda fn, rows, workers=None: every(fn, rows, workers or min(CAP, len(rows)))
before = listen_counters()
rc = 0
try:
    trial.main(sys.argv[1])
except BaseException as e:
    import traceback
    traceback.print_exc()
    Path(os.environ["RESULT"]).write_text(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"[:600]}))
    rc = 1
after = listen_counters()
somaxconn = Path("/proc/sys/net/core/somaxconn").read_text().strip()
print("LISTEN", {k: after[k] - before[k] for k in after}, "somaxconn", somaxconn, flush=True)
trial.stop_servers()
sys.stdout.flush(); sys.stderr.flush()
os._exit(rc)
