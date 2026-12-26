import common as c

def image(a):
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    p = c.Probe()
    kw = [{}, {"enable_cpu_offload": True}][a]
    with p.phase("load"): m = Omni(model=c.model("image"), **kw)
    out = []
    with p.phase("run"):
        for i, prompt in enumerate(c.inputs("image")):
            res = m.generate({"prompt": prompt, "modalities": ["image"]}, OmniDiffusionSamplingParams(height=1024, width=1024, num_inference_steps=4, seed=i))
            r = res[0]
            imgs = getattr(r, "images", None) or getattr(r.request_output, "images", None) or r.request_output[0].images
            out.extend(imgs)
    if out and not hasattr(out[0], "convert"):
        from diffusers.utils import numpy_to_pil
        out = [im for x in out for im in numpy_to_pil(x)]
    p.done("image", out, kw)

if __name__ == "__main__":
    c.main({"image": image})
