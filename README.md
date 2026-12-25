# Research inference engines

A study, built with [Paperflow](https://github.com/paperflow-org/paperflow), of whether the inference software noticeably changes how efficiently the same model runs.

**Status: just created.** No hypothesis has been drafted, no decision rule frozen and no data collected.

## Question

When the model and the card stay the same and only the software changes, does execution efficiency differ by enough to matter?

## Scope

- **Hardware:** one NVIDIA L40S (48 GB; `nvidia-smi` reports 46068 MiB). Every model in the study has to fit on that single card, including what the software needs to run it. No multi-GPU setups.
- **Software:** not yet selected. Candidates are vLLM, SGLang, TensorRT-LLM and llama.cpp.
- **Models, metrics and workloads:** not yet selected. The threshold for a "noticeable" difference has to be fixed in a decision rule before data is collected.

## Checks

```sh
paperflow validate
```

## License

Copyright 2026 NEU DataSpark. Licensed under the [Apache License 2.0](LICENSE). Third-party files under `sources/` keep their own licenses, listed in each `source.yaml`.
