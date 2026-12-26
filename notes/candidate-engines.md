# Candidate inference engines (surveyed 2026-12-25)

What could join the study under its one limit, a single NVIDIA L40S (Ada Lovelace, SM89, 48 GB). Versions and licenses come from each repository on GitHub. vLLM, SGLang, TensorRT-LLM, LMDeploy, MAX, vLLM-Omni, diffusers and faster-whisper ran on an L40S ([install-probe.md](install-probe.md)). The others have not been installed or run, so their L40S support is unchecked.

## Selected

Which program runs which workload is in [workloads.md](workloads.md), including faster-whisper, vLLM-Omni and diffusers. The table below covers the LLM engines.

| Engine | Latest release | License | Role |
| --- | --- | --- | --- |
| [vLLM](https://github.com/vllm-project/vllm) | v0.36.0 | Apache-2.0 | main comparison |
| [SGLang](https://github.com/sgl-project/sglang) | v1.0.1 | Apache-2.0 | main comparison |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | v1.3.0 | see repository | main comparison |
| [LMDeploy](https://github.com/InternLM/lmdeploy) | v0.18.0 | Apache-2.0 | main comparison |
| [MAX](https://github.com/modular/modular) | max/v26.8.0 | see repository | main comparison, if it runs on L40S |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | v1.2.0 | MIT | separate group |

MAX's [GPU compatibility page](https://max.modular.com/gpu/hardware-compatibility/) lists L40 (`sm_89`, the same architecture) and does not name L40S. MAX 26.8.0 ran its three workloads on an L40S in the [install probe](install-probe.md).

## Could be added

| Engine | Latest release | License | What to check first |
| --- | --- | --- | --- |
| [mistral.rs](https://github.com/EricLBuehler/mistral.rs) | v0.9.5 | MIT | throughput under concurrency on L40S |
| [LightLLM](https://github.com/ModelTC/LightLLM) | v1.2.0 | Apache-2.0 | support for the chosen model |
| [Sonar](https://github.com/dphnAI/sonar) (the former Aphrodite) | v0.26.0 | AGPL-3.0 | how far it differs from vLLM |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) | v1.7.6 | MIT | uses its own EXL3 quantization, so it would need a separate group like llama.cpp |

## Not usable here

| Project | Why |
| --- | --- |
| [DeepInfer](https://github.com/deepseek-ai/DeepInfer) (DeepSeek) | its README lists only NVIDIA SM100 and Ascend 950, and only DeepSeek-V4.1-Flash, whose checkpoint is about 510 GB |
| [xLLM](https://github.com/xLLM-AI/xllm) | its hardware table lists no NVIDIA GPU |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) | runs on CPU and GPU together, a different question |
| [Text Generation Inference](https://github.com/huggingface/text-generation-inference) | archived |
| [mini-sglang](https://github.com/sgl-project/mini-sglang), [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) | small teaching implementations without releases |
| [Dynamo](https://github.com/ai-dynamo/dynamo) | a serving layer on top of engines, not an engine |

DeepSeek's kernel libraries (FlashMLA, DeepGEMM) are parts an engine links, not engines to compare.
