# Are the image generators separate implementations?

Source read on 2026-12-25 at the versions of the [install probe](install-probe.md): diffusers v0.43.0, TensorRT-LLM v1.3.0, vLLM-Omni v0.34.0 and SGLang v1.0.1. MAX was not read.

The four programs have their own denoising transformer. diffusers, TensorRT-LLM and vLLM-Omni share the text encoder, the VAE and the scheduler. SGLang has its own version of all of them.

| Program | Denoising transformer | Text encoder | VAE and scheduler | Attention used on an L40S |
| --- | --- | --- | --- | --- |
| diffusers | own | transformers `Qwen3ForCausalLM` | own | PyTorch SDPA |
| TensorRT-LLM | own, on TensorRT-LLM layers | transformers | diffusers | PyTorch SDPA (`VANILLA`, the default) |
| vLLM-Omni | own, on vLLM layers | transformers | diffusers | FlashAttention |
| SGLang-Diffusion | own, with its own kernels | own | own | FlashAttention |

TensorRT-LLM and vLLM-Omni follow the diffusers design closely: both import its timestep embeddings, and vLLM-Omni marks several pipeline functions as copied from diffusers. Their transformers are still separate code.

## What the pictures show

PSNR of the first prompt's picture against diffusers, same seed: TensorRT-LLM 22.7 dB, vLLM-Omni 22.7 dB, SGLang 22.1 dB, MAX 10.9 dB. TensorRT-LLM against vLLM-Omni is 28.7 dB. The first three have the same composition as diffusers and differ in detail; MAX drew a different composition, which suggests other starting noise. SGLang shares no component with diffusers and still matches it about as well, so a similar picture is no sign of shared code.

## For the study

They count as separate programs. In image generation the comparison between diffusers, TensorRT-LLM and vLLM-Omni is mostly a comparison of the transformer and the runtime around it, since the other parts are the same code. How much of the time those parts take has not been measured. If they take a large share, the gap between the three will be small for a reason unrelated to tuning.
