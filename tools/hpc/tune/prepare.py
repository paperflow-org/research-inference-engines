"""CPU step: build an input set and its warm-up items, the same files for every program.

Usage: python3 prepare.py WORK [--measured] [text|asr|vlm|image ...], all four without names. Selections follow
rules/measurement.yaml: tuning_inputs or measured_inputs, seed, warmup_items and definitions.preprocessing.
The measured set uses the warm-up items of the tuning set, which are among neither, so build that one first.
"""
import ast, csv, io, json, math, random, sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download, list_repo_files
from PIL import Image
from transformers import AutoTokenizer

SEED, WARMUP = 20261225, 16
WINDOW = 30.0  # seconds; batch-settings leaves out longer recordings
MAX_PIXELS = 1280 * 28 * 28
MAX_LEN, MAX_NEW = 4096, 1024  # batch-settings: a request that would pass max_request_tokens is not used
GSM8K = ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866")
MMMU = ("MMMU/MMMU", "876ce5cb130f7f7e290ce4d9984357737d4db5cf")
PARTI = ("nateraw/parti-prompts", "944b156abfdad7627c3221b5ec4f6a6fb060a197")
TEXT_ASK = "\nPlease reason step by step, and put your final answer within \\boxed{}."
VLM_ASK = "\nThink step by step, then end your reply with 'Answer: <letter>'."

work = Path(sys.argv[1])
measured = "--measured" in sys.argv
tuning = work / "inputs" / "tuning"
out = work / "inputs" / ("measured" if measured else "tuning")
out.mkdir(parents=True, exist_ok=True)
parts = [a for a in sys.argv[2:] if a != "--measured"] or ["text", "asr", "vlm", "image"]


def fetch(repo, name):
    return hf_hub_download(repo[0], name, repo_type="dataset", revision=repo[1])


def write(name, rows):
    (out / f"{name}.json").write_text(json.dumps(rows))
    print(name, len(rows))


def warmup_of(name):
    return json.loads((tuning / f"{name}-warmup.json").read_text())


if "text" in parts:
    # text
    tok = AutoTokenizer.from_pretrained(work / "models/Qwen3-8B")
    split = "test" if measured else "train"
    table = pq.read_table(fetch(GSM8K, f"main/{split}-00000-of-00001.parquet")).to_pylist()


    def text_item(i):
        msg = [{"role": "user", "content": table[i]["question"] + TEXT_ASK}]
        return {"id": f"gsm8k-{split}-{i}",
                "prompt": tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False),
                "answer": table[i]["answer"].split("####")[-1].strip()}


    if measured:
        rows = [text_item(i) for i in range(len(table))]
        fit = [r for r in rows if len(tok(r["prompt"], add_special_tokens=False).input_ids) + MAX_NEW <= MAX_LEN]
        print("left out", len(rows) - len(fit), "questions over the length limit")
        write("text", fit)
        write("text-warmup", warmup_of("text"))
    else:
        chosen = random.Random(SEED).sample(range(len(table)), 500 + WARMUP)
        write("text", [text_item(i) for i in chosen[:500]])
        write("text-warmup", [text_item(i) for i in chosen[500:]])

if "asr" in parts:
    # speech
    source = work / "data/LibriSpeech" / ("test-clean" if measured else "dev-clean")
    refs = {}
    for trans in sorted(source.rglob("*.trans.txt")):
        for line in trans.read_text().splitlines():
            k, v = line.split(" ", 1)
            refs[k] = v
    files = sorted(source.rglob("*.flac"), key=lambda f: f.stem)
    if measured:
        chosen = [f for f in files if sf.info(f).duration <= WINDOW]
        print("left out", len(files) - len(chosen), "recordings longer than", WINDOW, "s")
    else:
        rng = random.Random(SEED)
        chosen = rng.sample(files, 500 + WARMUP)
        # a recording longer than the window is replaced by another one, so that the rest of the draw stays
        long = [i for i, f in enumerate(chosen) if sf.info(f).duration > WINDOW]
        spare = [f for f in files if f not in set(chosen) and sf.info(f).duration <= WINDOW]
        for i, f in zip(long, rng.sample(spare, len(long))):
            chosen[i] = f
        print("replaced", len(long), "recordings longer than", WINDOW, "s")
    arrays, rows = {}, []
    (out / "wav").mkdir(exist_ok=True)
    for f in chosen:
        wave, sr = sf.read(f, dtype="float32")
        assert sr == 16000
        wav = out / "wav" / f"{f.stem}.wav"
        sf.write(wav, wave, sr)
        arrays[f.stem] = wave
        rows.append({"key": f.stem, "wav": str(wav), "ref": refs[f.stem], "seconds": len(wave) / sr})
    if measured:
        warm = warmup_of("asr")
        stored = np.load(tuning / "asr.npz")
        arrays.update({r["key"]: stored[r["key"]] for r in warm})
    else:
        rows, warm = rows[:500], rows[500:]
    np.savez(out / "asr.npz", **arrays)
    write("asr", rows)
    write("asr-warmup", warm)

if "vlm" in parts:
    # image understanding
    def single_image_choices(split):
        found = []
        for name in sorted(n for n in list_repo_files(MMMU[0], repo_type="dataset", revision=MMMU[1])
                           if n.split("/")[-1].startswith(split + "-") and n.endswith(".parquet")):
            for r in pq.read_table(fetch(MMMU, name)).to_pylist():
                if r["question_type"] == "multiple-choice" and r["image_1"] and not any(r.get(f"image_{k}") for k in range(2, 8)):
                    found.append(r)
        return sorted(found, key=lambda r: r["id"])


    (out / "images").mkdir(exist_ok=True)


    def vlm_item(r):
        im = Image.open(io.BytesIO(r["image_1"]["bytes"])).convert("RGB")
        if im.width * im.height > MAX_PIXELS:
            scale = math.sqrt(MAX_PIXELS / (im.width * im.height))
            im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
        path = out / "images" / f"{r['id']}.png"
        im.save(path)
        options = ast.literal_eval(r["options"])
        letters = [chr(65 + i) for i in range(len(options))]
        listed = "\n".join(f"({a}) {o}" for a, o in zip(letters, options))
        return {"id": r["id"], "image": str(path), "question": f"{r['question']}\n{listed}{VLM_ASK}",
                "answer": r["answer"], "options": len(options)}


    if measured:
        tok = AutoTokenizer.from_pretrained(work / "models/Qwen3-VL-8B-Instruct")

        def fits(item):
            with Image.open(item["image"]) as im:  # one token per 32 x 32 pixels, plus the chat template
                pictures = math.ceil(im.width / 32) * math.ceil(im.height / 32)
            return pictures + len(tok(item["question"]).input_ids) + 32 + MAX_NEW <= MAX_LEN
        rows = [vlm_item(r) for r in single_image_choices("validation")]
        fit = [r for r in rows if fits(r)]
        print("left out", len(rows) - len(fit), "questions over the length limit")
        write("vlm", fit)
        write("vlm-warmup", warmup_of("vlm"))
    else:
        write("vlm", [vlm_item(r) for r in single_image_choices("dev")])
        write("vlm-warmup", [vlm_item(r) for r in random.Random(SEED).sample(single_image_choices("test"), WARMUP)])

if "image" in parts:
    # image generation: after one shuffle, 128 measured prompts, then 64 for tuning, then the warm-up ones
    with open(fetch(PARTI, "PartiPrompts.tsv"), newline="", encoding="utf-8") as f:
        prompts = [r["Prompt"] for r in csv.DictReader(f, delimiter="\t")]
    random.Random(SEED).shuffle(prompts)
    write("image", prompts[:128] if measured else prompts[128:192])
    write("image-warmup", warmup_of("image") if measured else prompts[192:192 + WARMUP])

