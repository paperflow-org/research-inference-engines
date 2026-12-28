# D-003 Collection protocol

Seven runs made after the timed rounds of D-002, to find out why SGLang speech recognition and MAX image understanding had failed. They are a diagnosis, not timed rounds: no result of the rule of H-001 uses them.

`tools/hpc/diag/diag.sbatch` (commit 4845515) runs one program's default configuration on the measured inputs, once for each value of a cap on the requests in flight. A cap of 0 hands every input over at once, as the timed rounds did. `diag.py` also counts how often the node's listen queues overflowed during the run. The counter covers the whole node, and the two jobs ran on `d4050` at the same time, each with its own card: the 5,246 overflows counted during the first capped MAX run are the same ones as in the failed SGLang run beside it.

`raw/runs.jsonl` holds one line per run, taken from each run's result file and log. The answers themselves are not kept, so quality was not scored.
