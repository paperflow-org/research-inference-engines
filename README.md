# Research inference engines

A study, built with [Paperflow](https://github.com/paperflow-org/paperflow), of whether the inference software noticeably changes how efficiently the same model runs.

**Status: one draft hypothesis.** [H-001](hypotheses/H-001.yaml) (equal tuning closes the gap between engines in offline batch inference) is split into four questions, one per workload. An [install probe](notes/install-probe.md) ran all 19 pairs of software and workload on one L40S. The decision rule of H-001 was frozen on 2026-12-25, with its settings and search spaces in [`rules/`](rules/). The tuning trials are recorded ([D-001](data/D-001/)); the timed rounds ([D-002](data/D-002/)) are set up but have not run yet.

## Question

When the model and the card stay the same and only the software changes, does execution efficiency differ by enough to matter?

## Scope

- **Hardware:** one NVIDIA L40S (48 GB; `nvidia-smi` reports 46068 MiB). Every model in the study has to fit on that single card, including what the software needs to run it. No multi-GPU setups.
- **Workload:** offline batch inference: a fixed set of prompts processed as one job. Online serving under concurrent load is out of scope.
- **Workloads, models and software:** text processing, speech recognition, image generation and image understanding; see [notes/workloads.md](notes/workloads.md). llama.cpp is a separate group.
- **Noticeable difference:** more than 20% in throughput. It goes into a decision rule before data is collected.

## Checks

```sh
paperflow validate
```

## License

Copyright 2026 NEU DataSpark. Licensed under the [Apache License 2.0](LICENSE). Third-party files under `sources/` keep their own licenses, listed in each `source.yaml`.
