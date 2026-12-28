# AGENTS.md

A Paperflow study (`STUDY.yaml`, name `inference-engines`) of whether the inference software noticeably changes how efficiently the same model runs on one NVIDIA L40S. The repository root is the study root.

## Rules

- Change the study with the `paperflow` CLI and the `paperflow-org:paperflow` Skill Kit declared in `.hagicode/project.yaml`. Do not copy those skills into this repository.
- Every model must fit on a single L40S. Do not add multi-GPU setups.
- The workload is offline batch inference. Do not add online serving load tests.
- Freeze a decision rule before its data is collected.
- Record the version of each piece of software, and the model weights and precision it ran, with every measurement.
- Keep compute utilization and memory occupancy apart.
- Write everything in English. Commit subjects use conventional prefixes (`feat:`, `docs:`, `chore:`).
- Do not commit model weights, corpora, `.paperflow/`, secrets or account details.
- GPU runs go to the Explorer cluster (Slurm). Do not start them unless asked. The Slurm job scripts are in `tools/hpc/` (`probe`, `trial`, `tune`, `round`, `diag`); the tuning entry points are `tools/hpc/tune/prepare.sbatch` and `tools/hpc/tune/tune.sbatch`, and the timed-round entry point is `tools/hpc/round/round.sbatch`.
- The scripts in `tools/analysis/` build the tables and charts in `products/`; do not edit those by hand. `gaps.py` writes P-001 to P-004, `checks.py` P-005 to P-008, `times.py` P-009, and `figures.py` draws the charts. Each file's docstring gives its command. After a rebuild, run `paperflow seal <id>` to update the product's hashes.
- `.gitea/workflows/sync-main.yml` fast-forwards GitHub's `main` to the NAS `main`. Push to `origin`; never force-push.

## Checks

```sh
paperflow validate
paperflow verify     # recorded hashes of data, sources and product outputs
```
