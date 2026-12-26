import common as c

def image(a):
    import torch
    from diffusers import Flux2KleinPipeline
    p = c.Probe()
    with p.phase("load"):
        pipe = Flux2KleinPipeline.from_pretrained(c.model("image"), torch_dtype=torch.bfloat16)
        pipe.to("cuda") if a == 0 else pipe.enable_model_cpu_offload()
    prompts = c.inputs("image")
    with p.phase("run"):
        out = pipe(prompt=prompts, height=1024, width=1024, num_inference_steps=4, guidance_scale=1.0, generator=torch.Generator("cuda").manual_seed(0)).images
    p.done("image", out, {"cpu_offload": bool(a), "batch": len(prompts)})

if __name__ == "__main__":
    c.main({"image": image})
