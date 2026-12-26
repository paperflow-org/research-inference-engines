import time, common as c

def asr(a):
    from faster_whisper import WhisperModel, BatchedInferencePipeline
    p = c.Probe()
    with p.phase("load"): m = WhisperModel(str(c.WORK / "models/whisper-large-v3-turbo-ct2"), device="cuda", compute_type="float16")
    clips = c.audio()
    with p.phase("run"): out = ["".join(s.text for s in m.transcribe(w, language="en")[0]) for w in clips]
    # the library's batched path works inside one recording, so short utterances may gain little from it
    t = time.time(); batched = BatchedInferencePipeline(model=m)
    out_b = ["".join(s.text for s in batched.transcribe(w, language="en", batch_size=16)[0]) for w in clips]
    extra = {"batched_run_s": round(time.time() - t, 2), "batched_wer": c.check("asr", out_b)["wer"]}
    p.done("asr", out, {"compute_type": "float16", "mode": "one file at a time, library defaults", **extra})

if __name__ == "__main__":
    c.main({"asr": asr})
