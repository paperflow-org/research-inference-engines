# Workloads and models (chosen 2026-12-25)

Chosen by the study owner. Every model has to fit on one NVIDIA L40S (46068 MiB). Sizes are the weight files only; the memory a run needs is larger and is not yet measured.

| Question | Workload | Model (revision) | Weights | License | Software |
| --- | --- | --- | --- | --- | --- |
| Q-001 | text processing | `Qwen/Qwen3-8B` (`b968826d`), BF16 | 16.4 GB | Apache-2.0 | vLLM, SGLang, TensorRT-LLM, LMDeploy, MAX |
| Q-002 | speech recognition | `openai/whisper-large-v3-turbo` (`41f01f3f`), FP16 | 1.6 GB | MIT | vLLM, SGLang, TensorRT-LLM, faster-whisper |
| Q-003 | image generation | `black-forest-labs/FLUX.2-klein-4B` (`e7b7dc27`), BF16 | 16.0 GB | Apache-2.0 | SGLang, TensorRT-LLM, MAX, vLLM-Omni, diffusers |
| Q-004 | image understanding | `Qwen/Qwen3-VL-8B-Instruct` (`0c351dd0`), BF16 | 17.5 GB | Apache-2.0 | vLLM, SGLang, TensorRT-LLM, LMDeploy, MAX |

The software lists come from model code in each repository on 2026-12-25. Nothing has been installed or run.

## To check before the decision rule is frozen

- Whether every listed program runs its model on an L40S. MAX does not name L40S in its GPU list.
- SGLang-Diffusion's memory use for FLUX.2 klein: another project measured a peak of 64.7 GiB on an H100 (S-014), more than an L40S holds.
- LMDeploy and MAX have no Whisper transcription, so speech recognition leaves them out. LMDeploy's `whisper.py` holds encoder layers only.
- faster-whisper runs a CTranslate2 conversion of the weights; record the conversion and keep FP16.
- Image outputs differ between programs for the same seed (S-014 reports about 12.5 dB PSNR against diffusers), so image quality needs a measure that does not compare pixels.
