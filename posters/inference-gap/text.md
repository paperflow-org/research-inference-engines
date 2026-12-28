## question

Many programs can run the same model on the same card. **Does the choice still matter once each one is tuned?**

## expected

Before collecting data we wrote down: the gap is above {{literal: 20%}} at default settings and at most {{literal: 20%}} after equal tuning, in all four tasks.

## gap

The gap is how much faster the fastest program is than the slowest. No task came down to the {{literal: 20%}} line. Without SGLang, which had failed runs, speech is still {{cell:inf:P-001#asr@rest_tuned}}. The figure shows image understanding at the quality margin the rule ended with, {{cell:inf:P-001#vlm@gap_tuned}}, almost all of it from MAX.

## fast

vLLM led in text, speech and image understanding, TensorRT-LLM in image generation. The leading image generators are too close to rank. This view was not part of the fixed rule.

## close

Try a few programs on your own inputs. Tuning one program does not replace that comparison.

## method

- {{literal: 20}} tuning trials per program and task
- {{literal: 5}} timed rounds, default and tuned
- Output quality checked before speed is compared
- All inputs handed over at once

## limits

One card, one model per task, short inputs, no online serving, one random search per program, causes not studied. Image generation and image understanding clear the line only narrowly, and not under the strictest checks.

## study

The study records every run, the frozen rule and the scripts that draw these figures.
