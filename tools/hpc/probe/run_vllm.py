import sys, common as c

# attempt 0 is the default configuration; later attempts are the smallest change tried after a failure
def llm(workload, attempt):
    from vllm import LLM
    kw = [{}, {"max_model_len": 4096}, {"max_model_len": 4096, "gpu_memory_utilization": 0.95}][attempt]
    if c.MAX_LEN and workload in ("text", "vlm"): kw = {**kw, "max_model_len": c.MAX_LEN}
    return LLM(model=c.model(workload), **kw), kw

def text(a):
    from vllm import SamplingParams
    p = c.Probe()
    with p.phase("load"): m, kw = llm("text", a)
    with p.phase("run"): out = m.generate([r["prompt"] for r in c.inputs("text")], SamplingParams(temperature=0, max_tokens=32))
    p.done("text", [o.outputs[0].text for o in out], kw)

def asr(a):
    from vllm import SamplingParams
    p = c.Probe()
    with p.phase("load"): m, kw = llm("asr", 0 if a == 0 else a)
    reqs = [{"prompt": c.WHISPER_PROMPT, "multi_modal_data": {"audio": (w, 16000)}} for w in c.audio()]
    with p.phase("run"): out = m.generate(reqs, SamplingParams(temperature=0, max_tokens=200))
    p.done("asr", [o.outputs[0].text for o in out], kw)

def vlm(a):
    from vllm import SamplingParams
    p = c.Probe()
    with p.phase("load"): m, kw = llm("vlm", a)
    chats = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": c.data_url(r["image"])}}, {"type": "text", "text": r["question"]}]}] for r in c.inputs("vlm")]
    with p.phase("run"): out = m.chat(chats, SamplingParams(temperature=0, max_tokens=16))
    p.done("vlm", [o.outputs[0].text for o in out], kw)

if __name__ == "__main__":
    c.main({"text": text, "asr": asr, "vlm": vlm})
