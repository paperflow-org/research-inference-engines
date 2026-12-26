# Install probe on one L40S (2026-12-25)

All 19 pairs of software and workload in [workloads.md](workloads.md) ran their model on one NVIDIA L40S (46068 MiB, driver 595.58.03). 14 ran with the program's default settings and 5 needed a changed setting. A follow-up run the same evening fixed batching in SGLang speech recognition and checked a common length limit of 4096 tokens.

This probe answers only whether each pair runs. Its inputs are tiny and nothing was warmed up or repeated, so it gives no throughput numbers for the study.

## Method

- Inputs: 32 short arithmetic prompts, the first 32 utterances of LibriSpeech `test-clean`, 8 synthetic pictures of coloured shapes with a question each, and 4 image prompts at 1024×1024 and 4 steps.
- Each pair was tried with default settings first. After a failure, up to two small changes were tried.
- vLLM, SGLang, TensorRT-LLM, LMDeploy, MAX and vLLM-Omni ran under Apptainer from the official images pinned in [`images.txt`](../tools/hpc/probe/images.txt). diffusers and faster-whisper have no such image and ran from Python environments.
- Model revisions are pinned in [`models.txt`](../tools/hpc/probe/models.txt). faster-whisper ran a CTranslate2 conversion of the Whisper weights in float16.

## Versions

| Software | Version | torch | transformers |
| --- | --- | --- | --- |
| vLLM | 0.36.0 | 2.14.0+cu132 | 5.27.0 |
| SGLang | 1.0.1 (diffusers 0.37.0) | 2.15.0+cu134 | 5.19.0 |
| TensorRT-LLM | 1.3.0 (diffusers 0.40.0) | 2.14.0a0+nv26.09 | 5.5.4 |
| LMDeploy | 0.18.0 | 2.12.1+cu126 | 5.17.0 |
| MAX | image 26.8.0, max-contrib 26.8.0 | not listed | 5.12.1 |
| vLLM-Omni | 0.34.0 (vllm 0.34.0, diffusers 0.42.0) | 2.14.0+cu130 | 5.22.0 |
| diffusers | 0.43.0 | 2.11.0+cu128 | 5.27.1 |
| faster-whisper | 1.2.1 (CTranslate2 4.9.5) | not used | not used |

## Results

"Default" means the pair ran with no setting of ours. A dash means the pair is not in the study.

| Software | Text | Speech | Image generation | Image understanding |
| --- | --- | --- | --- | --- |
| vLLM | default | default | – | `max_model_len=4096` |
| SGLang | default | `--chunked-prefill-size -1` | default | default |
| TensorRT-LLM | default | several settings | default | `max_seq_len=4096` |
| LMDeploy | default | – | – | default |
| MAX | default | – | default | `--max-length 4096` |
| vLLM-Omni | – | – | default | – |
| diffusers | – | – | default | – |
| faster-whisper | – | default | – | – |

Sanity checks on the runs that worked: text answered 31 of 32 prompts correctly in every program and image understanding 8 of 8. Speech word error rate on the 32 utterances was 1.66% (vLLM), 1.66% (SGLang), 1.51% (TensorRT-LLM) and 1.21% (faster-whisper one file at a time; 0.90% with `BatchedInferencePipeline`, batch size 16). Every image generator returned 4 pictures, and the samples we opened were normal pictures.

## Failures with default settings

- **vLLM, image understanding.** The model's default length is 262144 tokens, and one request of that length needs 36.0 GiB of KV cache, more than is free.
- **TensorRT-LLM, image understanding.** CUDA ran out of memory while the engine was being created.
- **MAX, image understanding.** An assertion in `VisionEncoderCache`: the memory budget left for it was zero or less.
- **TensorRT-LLM, speech.** "Encoder-decoder models require kv_cache_config.cross_kv_cache_fraction to be set". The run that worked uses the settings of TensorRT-LLM's own Whisper test (`attn_backend="TRTLLM"`, overlap scheduler and chunked prefill off, block reuse off, `cross_kv_cache_fraction=0.5`, Python scheduler) with `max_batch_size=32`. They are in [`run_trtllm.py`](../tools/hpc/probe/run_trtllm.py).
- **SGLang, speech.** With 32 transcription requests in flight the scheduler stops with `AssertionError: Expected 8, got -404`. The default prefill chunk of 4096 tokens holds two requests of 1504 tokens and then 1088 tokens of a third, which is less than the 1500-token Whisper encoder input; SGLang 1.0.1 counts the encoder input as one block (`prepare_encoder_info_extend` in `schedule_batch.py`) and the count goes negative. `--chunked-prefill-size -1` turns chunking off, and all 32 requests then ran together with a word error rate of 1.66%. `--chunked-prefill-size 65536` does not work: SGLang then finds no memory left for the KV cache and does not start. SGLang disables its radix cache for Whisper by itself, so `--disable-radix-cache`, which we had also tried, changes nothing.

## Common length limit

[`rules/batch-settings.yaml`](../rules/batch-settings.yaml) limits every text and image-understanding request to 4096 tokens, prompt and output together. With that limit set, vLLM, SGLang, TensorRT-LLM, LMDeploy and MAX each ran both workloads: 31 of 32 text prompts and 8 of 8 pictures correct. Each program's log shows the limit. The three image-understanding failures above do not occur at this length.

## What the environment needs

- MAX writes into `/opt/venv` at start (Mojo cache and `modular.cfg`), which is read-only in the image. `--writable-tmpfs` was too small. An overlay directory on the node's local disk works.
- MAX 26.8.0 keeps its Qwen3 text generation in the `max-contrib` package, which `max-nvidia-full` leaves out.
- The compute nodes set an HTTP proxy. It answered requests to `127.0.0.1` with 403, so the job script unsets the proxy variables.

## Memory

`nvidia-smi` memory was sampled every 500 ms. It is occupancy: the LLM engines reserve most of the card for KV cache ahead of time, so their peaks of 38 to 45 GiB do not say how much the model needs.

Peak occupancy during image generation:

| Software | Peak (MiB) | Pictures per call |
| --- | --- | --- |
| SGLang | 17648 | 1 |
| MAX | 20087 | 1 |
| vLLM-Omni | 20253 | 1 |
| TensorRT-LLM | 21338 | 1 |
| diffusers | 33807 | 4 |

The diffusers figure is for a batch of 4, so it does not compare with the others. SGLang-Diffusion turned component offload off by itself (`dit_cpu_offload=False`). Another project reported a peak of 64.7 GiB for it on an H100 (S-014); we did not see that here.

## Default settings and search spaces

The study owner agreed that a setting a program cannot run without counts as part of its default configuration. The rule in H-001 takes its settings from [`rules/batch-settings.yaml`](../rules/batch-settings.yaml), [`rules/measurement.yaml`](../rules/measurement.yaml) and [`rules/tuning-space.yaml`](../rules/tuning-space.yaml).

Every value in the search spaces was run at least once on an L40S, on the probe's small inputs ([`tools/hpc/trial/`](../tools/hpc/trial/)). The runs show that the settings start and give sane output. They say nothing about speed. Parameter names and defaults were read from the installed versions with `dump.sbatch`.

What the runs changed:

- **TensorRT-LLM speech needs three settings**, where the draft rule had one. It fails without `cross_kv_cache_fraction: 0.5`, without `enable_block_reuse: false` (`use_python_scheduler` also avoids that crash, but changes the scheduler) and without `max_input_len: 1500` (the default of 1024 is shorter than Whisper's encoder input). With the three, the word error rate on the probe's utterances is 1.51%.
- **SGLang image batching needs its server.** The offline `DiffGenerator` works through a list one request at a time, so a trial with `batching_max_size` above 1 runs `sglang serve`.
- **SGLang image generation with `torch.compile` is slow to start.** The first run with batching 2 did not finish in 10 minutes; a later one took under 4 minutes with the compile cache filled. A trial has 30 minutes.
- **One combination does not run.** TensorRT-LLM image generation fails with FlashInfer attention, CUDA graphs and a batch above 1 together. Each of the three settings works without the others, so such a draw is drawn again.
- **faster-whisper's library default is a beam of 5 with temperature fallback.** The study decodes greedily with one beam, as for the other programs.

The image generators are separate implementations that share some components; see [image-engines.md](image-engines.md).

## Scripts

[`tools/hpc/probe/`](../tools/hpc/probe/) holds the Slurm jobs, submitted with `WORK` set to a scratch directory, in this order: `fetch.sbatch` (models, audio, Python environments), `pull.sbatch` (`NAMES` lists images), `max-contrib.sbatch`, `prepare.sbatch` (inputs), then `run-all.sbatch`, or `run.sbatch` with `ENGINE` and `LOADS`. Finished runs are skipped when a job is submitted again. `followup.sbatch` is the follow-up run: the SGLang speech settings and the common length limit (`MAX_LEN`). `dump.sbatch` prints each installed program's settings.

[`tools/hpc/trial/`](../tools/hpc/trial/) runs one configuration per process. `make_smoke.py` writes `smoke.tsv` from the search spaces; `smoke.sbatch` runs it (`ENGINES` picks the programs, `ROWS` another list, `TIMEOUT` the limit in seconds).
