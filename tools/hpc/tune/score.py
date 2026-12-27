"""Turn trial outputs into throughput and quality (rules/measurement.yaml: throughput, quality).

Usage: python3 score.py WORK [INPUT_SET RESULTS], by default the tuning inputs and tune/results. Writes
<trial>.score.json beside every successful result that has none, and trials.jsonl beside the results folder.
Runs in the diffusers environment, which has torch, transformers and pillow.
"""
import hashlib, json, os, re, sys
from pathlib import Path

work = Path(sys.argv[1])
inputs = work / "inputs" / (sys.argv[2] if len(sys.argv) > 2 else "tuning")
results = Path(sys.argv[3]) if len(sys.argv) > 3 else work / "tune" / "results"


def number(text):
    text = text.replace(",", "").replace("$", "")
    try:
        return float(text)
    except ValueError:
        return None


def gsm8k_answer(output):
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", output)
    found = re.findall(r"-?\$?\d[\d,]*(?:\.\d+)?", boxed[-1] if boxed else output)
    return number(found[-1]) if found else None


def choice(output, options):
    letters = "".join(chr(65 + i) for i in range(options))
    for pattern in (rf"(?i:answer)\**\s*(?i:is)?\s*[:：]?\s*\**\(?([{letters}])\b", rf"\(([{letters}])\)", rf"\b([{letters}])\b"):
        found = re.findall(pattern, output)
        if found:
            return found[-1]
    return None


def words(s):
    return re.sub(r"[^a-z0-9' ]", " ", s.lower()).split()


def word_error_rate(refs, hyps):
    errors = total = 0
    for r, h in zip(refs, hyps):
        r, h = words(r), words(h)
        row = list(range(len(h) + 1))
        for i, rw in enumerate(r, 1):
            prev, row[0] = row[0], i
            for j, hw in enumerate(h, 1):
                prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (rw != hw))
        errors += row[-1]
        total += len(r)
    return errors / total


tokenizers = {}


def tokens(model, outputs):
    from transformers import AutoTokenizer
    if model not in tokenizers:
        tokenizers[model] = AutoTokenizer.from_pretrained(work / "models" / model)
    return sum(len(tokenizers[model](o, add_special_tokens=False).input_ids) for o in outputs)


clip = None


def clip_scores(paths, prompts):
    global clip
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if clip is None:
        folder = work / "models/clip-vit-large-patch14"
        clip = CLIPModel.from_pretrained(folder).eval().to(device), CLIPProcessor.from_pretrained(folder)
    model, processor = clip
    scores = []
    for start in range(0, len(paths), 16):
        batch = processor(text=prompts[start:start + 16], images=[Image.open(p) for p in paths[start:start + 16]],
                          return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            out = model(**batch)
        image = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        text = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        scores += (image * text).sum(-1).tolist()
    return scores


def score(workload, result):
    rows = json.loads((inputs / f"{workload}.json").read_text())
    if workload == "text":
        right = sum(gsm8k_answer(o) == number(r["answer"]) for r, o in zip(rows, result["outputs"]))
        return tokens("Qwen3-8B", result["outputs"]), "output tokens", right / len(rows), "accuracy"
    if workload == "vlm":
        right = sum(choice(o, r["options"]) == r["answer"] for r, o in zip(rows, result["outputs"]))
        return tokens("Qwen3-VL-8B-Instruct", result["outputs"]), "output tokens", right / len(rows), "accuracy"
    if workload == "asr":
        return (sum(r["seconds"] for r in rows), "audio seconds",
                word_error_rate([r["ref"] for r in rows], result["outputs"]), "word error rate")
    paths = [Path(result["images"]) / f"{i}.png" for i in range(len(rows))]
    scores = clip_scores(paths, rows)
    return len(rows), "images", sum(scores) / len(scores), "CLIP score"


def main():
    for path in sorted(results.glob("*.json")):
        if path.name.endswith(".score.json") or path.with_suffix(".score.json").exists():
            continue
        result = json.loads(path.read_text())
        if not result.get("ok"):
            continue
        try:
            work_done, unit, quality, metric = score(result["workload"], result)
        except Exception as e:
            print("NOT SCORED", path.name, type(e).__name__, str(e)[:300])
            continue
        out = {"work": round(work_done, 2), "work_unit": unit, "throughput": round(work_done / result["run_s"], 4),
               "quality": round(quality, 5), "quality_metric": metric}
        path.with_suffix(".score.json").write_text(json.dumps(out))
        print("SCORE", path.stem, json.dumps(out), "run_s", result["run_s"])
    summarise()


def summarise():
    """trials.jsonl: one line per finished trial, without the outputs, which stay in the results folder."""
    lines = []
    for path in sorted(results.glob("*.json")):
        if path.name.endswith(".score.json"):
            continue
        result = json.loads(path.read_text())
        outputs = result.pop("outputs", None)
        if outputs is not None:
            result["outputs_sha256"] = hashlib.sha256(json.dumps(outputs).encode()).hexdigest()
        result.pop("images", None)
        scored = path.with_suffix(".score.json")
        if scored.exists():
            result.update(json.loads(scored.read_text()))
        lines.append(json.dumps({"trial_id": path.stem, **result}))
    target = results.parent / "trials.jsonl"
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("".join(line + "\n" for line in lines))
    tmp.replace(target)
    print("summary", len(lines), "trials")


if __name__ == "__main__":
    main()
