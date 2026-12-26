# 256 samples per setting (pilot, 2026-12-24)

Every setting processes the same 256 samples, shared equally by its processes, under MPS on an L40S. One run per setting; one job per model, so the settings of a model share a node (text `12887776` on `d4051`, image `12887777` and speech recognition `12887785` on `d4050`). Pilot numbers, not study data: no decision rule was frozen. Script: `tools/hpc/replicas/total.sbatch`. All lines: [total-256/results.txt](total-256/results.txt).

The samples repeat one text prompt, four image prompts and eight audio clips.

## Seconds to finish the 256 samples, and p95 latency of one request or batch (s)

Model loading is not in the seconds; it took 13 to 52 s per setting, warm-up included.

| Setting (processes x batch) | Text | Image | Speech recognition |
| --- | --- | --- | --- |
| 1 x 1 | 411.9, 1.62 | 120.2, 0.47 | 67.6, 0.32 |
| 2 x 1 | 220.9, 1.73 | 104.6, 0.83 | 55.6, 0.56 |
| 4 x 1 | 196.1, 3.07 | 106.5, 1.68 | 39.6, 0.77 |
| 8 x 1 | 182.6, 5.73 | 110.3, 3.48 | 38.8, 1.50 |
| 1 x 4 | 105.1, 1.65 | 95.1, 1.49 | 23.6, 0.39 |
| 1 x 8 | 53.5, 1.69 | 93.3, 2.94 | 15.5, 0.49 |
| 1 x 16 | 30.0, 1.88 | 96.2, 6.08 | 11.6, 0.80 |
| 1 x 32 | 20.7, 2.59 | 98.2, 12.32 | 9.7, 1.22 |
| 2 x 4 | 62.6, 1.96 | 94.3, 2.96 | 18.7, 0.76 |
| 2 x 8 | 36.0, 2.26 | 95.7, 6.01 | 13.7, 1.00 |
| 2 x 16 | 23.2, 2.93 | 97.3, 12.19 | 10.9, 1.45 |
| 4 x 2 | 95.9, 3.01 | 101.1, 3.18 | 25.3, 1.01 |

## What it shows

- One process batching was the fastest way for text (1 x 32: 20.7 s, 20 times faster than 1 x 1) and speech recognition (1 x 32: 9.7 s, 7 times). Replicas at batch 1 reached 2.3 and 1.7 times.
- Image generation stayed near 2.7 per second whatever the setting: 93 s at best (1 x 8) against 120 s for 1 x 1.
- With the same number in flight (8, 16 or 32), one process was faster than any split for text and speech recognition; for image the difference at 16 and 32 was under 1 s.

## For H-005, under the proposed limit of 1.5 times the solo p95

- Text: best batch within the limit is 16 (busy share 0.90); no replica setting within the limit was faster. Agrees with the prediction.
- Image: best batch is 1 (share 0.94); no replica setting is within the limit. Agrees.
- Speech recognition: best batch is 4 (share 0.55), where the prediction expects replicas to add at least 20%, but no replica setting is within the limit. Against the prediction. Batch 8 missed the limit by 3%, so this case turns on the limit.
