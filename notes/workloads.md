# Workloads and models (chosen 2026-12-25)

Chosen by the study owner. Every model has to fit on one NVIDIA L40S (46068 MiB). Sizes are the weight files only; the memory a run needs is larger.

| Question | Workload | Model (revision) | Weights | License | Software |
| --- | --- | --- | --- | --- | --- |
| Q-001 | text processing | `Qwen/Qwen3-8B` (`b968826d`), BF16 | 16.4 GB | Apache-2.0 | vLLM, SGLang, TensorRT-LLM, LMDeploy, MAX |
| Q-002 | speech recognition | `openai/whisper-large-v3-turbo` (`41f01f3f`), FP16 | 1.6 GB | MIT | vLLM, SGLang, TensorRT-LLM, faster-whisper |
| Q-003 | image generation | `black-forest-labs/FLUX.2-klein-4B` (`e7b7dc27`), BF16 | 16.0 GB | Apache-2.0 | SGLang, TensorRT-LLM, MAX, vLLM-Omni, diffusers |
| Q-004 | image understanding | `Qwen/Qwen3-VL-8B-Instruct` (`0c351dd0`), BF16 | 17.5 GB | Apache-2.0 | vLLM, SGLang, TensorRT-LLM, LMDeploy, MAX |

The software lists come from model code in each repository on 2026-12-25. All 19 pairs ran on an L40S the same day, 5 of them only with a changed setting; see [install-probe.md](install-probe.md).

## To check before the decision rule is frozen

- The two open points in [install-probe.md](install-probe.md): the TensorRT-LLM speech default and the tuning search spaces.
- Settings and measurement are drafted in [rules/batch-settings.yaml](../rules/batch-settings.yaml) and [rules/measurement.yaml](../rules/measurement.yaml). faster-whisper's default is one file at a time, and its batched pipeline is open to tuning.
- LMDeploy and MAX have no Whisper transcription, so speech recognition leaves them out. LMDeploy's `whisper.py` holds encoder layers only.
- faster-whisper runs a CTranslate2 conversion of the weights; record the conversion and keep FP16.
- Image outputs differ between programs for the same seed (S-014 reports about 12.5 dB PSNR against diffusers), so image quality needs a measure that does not compare pixels.
