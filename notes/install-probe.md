# Install probe on one L40S (2026-12-25)

All 19 pairs of software and workload in [workloads.md](workloads.md) ran their model on one NVIDIA L40S (46068 MiB, driver 595.58.03). 14 ran with the program's default settings and 5 needed a changed setting. One of the 5, SGLang speech recognition, ran only with one request at a time, so it has no working batch path yet.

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
| SGLang | default | `--disable-radix-cache`, one request at a time | default | default |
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
- **SGLang, speech.** With 32 transcription requests in flight the scheduler stops with `AssertionError: Expected 8, got -404`, with and without `--disable-radix-cache`. `--mem-fraction-static 0.7` also failed. It ran with the radix cache disabled and one request at a time. We did not try one request at a time with the cache on, so we don't know whether the flag is needed.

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

## To settle before the decision rule is frozen

- **Default settings.** Three programs need a length limit to run image understanding. The rule has to say which length every program gets.
- **SGLang speech.** Either find settings that batch, or report that it has no batch path and leave it out of Q-002.
- **faster-whisper.** Choose between one file at a time and `BatchedInferencePipeline`. The batched run was not faster on these short utterances (3.29 s against 2.64 s, one run each).
- **Independence of the image generators.** The first picture from diffusers, TensorRT-LLM and vLLM-Omni looked almost identical. Check how much pipeline code they share before counting them as separate implementations.

## Scripts

[`tools/hpc/probe/`](../tools/hpc/probe/) holds the Slurm jobs, submitted with `WORK` set to a scratch directory, in this order: `fetch.sbatch` (models, audio, Python environments), `pull.sbatch` (`NAMES` lists images), `max-contrib.sbatch`, `prepare.sbatch` (inputs), then `run-all.sbatch`, or `run.sbatch` with `ENGINE` and `LOADS`. Finished runs are skipped when a job is submitted again.
