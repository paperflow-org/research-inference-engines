"""CPU step: build the small probe inputs once, so every program gets the same ones."""
import json, random, sys
from pathlib import Path
import numpy as np, soundfile as sf
from PIL import Image, ImageDraw
from transformers import AutoTokenizer

work = Path(sys.argv[1]); out = work / "probe-inputs"; out.mkdir(exist_ok=True)
rng = random.Random(0)

tok = AutoTokenizer.from_pretrained(work / "models/Qwen3-8B")
text = []
for _ in range(32):
    a, b = rng.randint(10, 99), rng.randint(10, 99)
    msg = [{"role": "user", "content": f"What is {a} + {b}? Answer with the number only."}]
    text.append({"prompt": tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False), "answer": str(a + b)})
(out / "text.json").write_text(json.dumps(text))

asr, arrays = [], {}
files = sorted((work / "data/LibriSpeech/test-clean").rglob("*.flac"))[:32]
refs = {}
for t in sorted((work / "data/LibriSpeech/test-clean").rglob("*.trans.txt")):
    for line in t.read_text().splitlines():
        k, v = line.split(" ", 1); refs[k] = v
for i, f in enumerate(files):
    wave, sr = sf.read(f, dtype="float32"); assert sr == 16000
    wav = out / f"asr-{i:02d}.wav"; sf.write(wav, wave, sr)
    arrays[f"a{i:02d}"] = wave
    asr.append({"key": f"a{i:02d}", "wav": str(wav), "ref": refs[f.stem], "seconds": len(wave) / sr})
np.savez(out / "asr.npz", **arrays)
(out / "asr.json").write_text(json.dumps(asr))

vlm = []
colors = {"red": (220, 30, 30), "green": (30, 160, 60), "blue": (30, 70, 210), "yellow": (240, 210, 20)}
for i in range(8):
    name = list(colors)[i % 4]
    im = Image.new("RGB", (448, 448), "white"); d = ImageDraw.Draw(im)
    box = (100 + 5 * i, 100, 330 + 5 * i, 330)
    d.ellipse(box, fill=colors[name]) if i % 2 else d.rectangle(box, fill=colors[name])
    p = out / f"vlm-{i}.png"; im.save(p)
    vlm.append({"image": str(p), "question": "What color is the shape in this image? Answer with one word.", "answer": name})
(out / "vlm.json").write_text(json.dumps(vlm))
(out / "image.json").write_text(json.dumps(["a red bicycle leaning against a brick wall", "a bowl of ramen on a wooden table, top view",
                                             "a lighthouse on a cliff at sunset", "a robot reading a book in a library"]))
print("inputs ready:", len(text), "text,", len(asr), "audio,", len(vlm), "vision")
