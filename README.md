# Research inference engines

A study, built with [Paperflow](https://github.com/paperflow-org/paperflow), of whether the inference software noticeably changes how efficiently the same model runs.

**Status: H-001 is refuted (2026-12-27).** Equal tuning did not bring the gap between the fastest and the slowest software down to 20% in any of the four workloads. The [report](presentation/text.md) gives the numbers, the runs that failed and what the result does not show; `paperflow viewer` shows it with its charts. The data are the tuning trials ([D-001](data/D-001/)) and five timed rounds ([D-002](data/D-002/)), plus seven later runs that diagnose the two failures ([D-003](data/D-003/)) and that the rule does not use. The decision rule and its settings are in [`rules/`](rules/). [H-002](hypotheses/H-002.yaml) has no verdict.

There is also a draft [paper](papers/inference-gap/text.md) and a 36x24 in [poster](posters/inference-gap/); `paperflow viewer` shows both.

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
