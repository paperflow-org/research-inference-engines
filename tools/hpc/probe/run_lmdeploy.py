import common as c

def pipe(workload, attempt):
    from lmdeploy import pipeline, PytorchEngineConfig, TurbomindEngineConfig
    kw = [{}, {"backend_config": TurbomindEngineConfig(max_context_token_num=4096)}, {"backend_config": PytorchEngineConfig(session_len=4096)}][attempt]
    used = {k: str(v)[:80] for k, v in kw.items()}
    if c.MAX_LEN:
        # keep the backend LMDeploy picks by itself: TurboMind for Qwen3, PyTorch for Qwen3-VL
        config = TurbomindEngineConfig if workload == "text" else PytorchEngineConfig
        kw = {"backend_config": config(session_len=c.MAX_LEN)}
        used = {"backend_config": config.__name__, "session_len": c.MAX_LEN}
    return pipeline(c.model(workload), **kw), used

def gen(n):
    from lmdeploy import GenerationConfig
    return GenerationConfig(max_new_tokens=n, do_sample=False)

def text(a):
    p = c.Probe()
    with p.phase("load"): m, kw = pipe("text", a)
    # the prompts already carry the chat template
    from lmdeploy.messages import GenerationConfig
    with p.phase("run"): out = m([r["prompt"] for r in c.inputs("text")], gen_config=GenerationConfig(max_new_tokens=32, do_sample=False), do_preprocess=False)
    p.done("text", [o.text for o in out], kw)

def vlm(a):
    from PIL import Image
    p = c.Probe()
    with p.phase("load"): m, kw = pipe("vlm", a)
    with p.phase("run"): out = m([(r["question"], Image.open(r["image"]).convert("RGB")) for r in c.inputs("vlm")], gen_config=gen(16))
    p.done("vlm", [o.text for o in out], kw)

if __name__ == "__main__":
    c.main({"text": text, "vlm": vlm})
