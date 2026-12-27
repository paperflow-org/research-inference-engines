Tuning trials of H-001, collected as `rules/measurement.yaml` (definition `tuning`), `rules/batch-settings.yaml` and `rules/tuning-space.yaml` say.

## Steps

1. `tools/hpc/tune/prepare.sbatch` builds the tuning inputs and their warm-up items once, so every program reads the same files.
2. `tools/hpc/tune/plan.py` writes `plan.tsv`: 20 trials for each of the 19 pairs of software and workload, 380 in all, with the draws fixed by the seed.
3. `tools/hpc/tune/tune.sbatch` runs the trials on one L40S each, one process per trial (`tools/hpc/trial/trial.py`): load, warm up, then the timed run. A trial cut off by the end of its job is run again and is not counted. A trial whose container did not start is treated the same way. For image understanding, every program gets the image before the question. Every server takes a free port, since two jobs on one node share the network. Trials run before this, while two servers met on one port, were discarded and run again. So were all trials of a job on a node whose NVIDIA driver was too old to start most programs; a job on such a node now stops at once.
4. `tools/hpc/tune/score.py`, at the end of each job, adds work, throughput and quality, and writes `trials.jsonl` without the model outputs.
5. `tools/hpc/tune/collect.py` turns that file into `raw/trials.jsonl` and `derived/trials.csv`, and adds the model revision (`tools/hpc/probe/models.txt`) and precision. The version of MAX is the tag of its image, since the image's package list leaves MAX out.

The model outputs stay in the cluster's scratch folder and are not part of the study. `raw/trials.jsonl` keeps their SHA-256.

Trials run on whichever L40S node Slurm gives them, so throughput of different trials also differs by node. The timed rounds (D-002) control for this; tuning does not. `runs.csv` lists every job, the node it ran on and what was set aside from it. The driver version is recorded from run R12 on and is 595.58.03 wherever it is recorded. Two jobs often ran on one node at the same time, each with its own card.
