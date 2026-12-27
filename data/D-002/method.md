Timed rounds of H-001, collected as `rules/measurement.yaml` (definition `round`) and `rules/batch-settings.yaml` say.

## Steps

1. `tools/hpc/tune/prepare.sbatch` with `MEASURED=1` builds the measured inputs: 1319 GSM8K questions, 2611 LibriSpeech test-clean utterances (9 longer than 30 seconds left out), 805 MMMU questions and 128 PartiPrompts prompts. Each run warms up on the same 16 items as a tuning trial.
2. `tools/hpc/round/plan.py` chooses the tuned configurations from D-001 and writes `plan.tsv`: 5 rounds of every workload, each program at its default and its tuned configuration, in an order shuffled with the round number.
3. `tools/hpc/round/round.sbatch` runs one round of one workload on one L40S, one process per run. A round that does not fit one job is continued by another job on the same node. A run cut off by the end of its job, or whose container did not start, is run again. A program that fails for its own reason is recorded.
4. `tools/hpc/tune/score.py`, at the end of each job, adds work, throughput and quality.
5. `tools/hpc/round/collect.py` turns the summary into `raw/rounds.jsonl` and `derived/rounds.csv`.

## Tuned configurations

Chosen before the first timed run: for each program and workload, the trial of D-001 with the highest throughput among those of comparable quality. An empty object means the default settings were the best, and the two runs of that program are then the same configuration.

| Workload | Program | Tuning trial | Settings |
| --- | --- | --- | --- |
| text | lmdeploy | 11 | `{"max_batch_size":256,"cache_max_entry_count":0.9}` |
| text | max | 5 | `{"max_batch_input_tokens":16384}` |
| text | sglang | 1 | `{}` |
| text | trtllm | 8 | `{"max_batch_size":256,"max_num_tokens":16384,"enable_chunked_prefill":true}` |
| text | vllm | 2 | `{"max_num_seqs":512,"max_num_batched_tokens":4096,"attention_backend":"FLASHINFER"}` |
| asr | faster-whisper | 19 | `{"batch_size":16,"num_workers":4}` |
| asr | sglang | 2 | `{"mem_fraction_static":0.7}` |
| asr | trtllm | 7 | `{"max_batch_size":64,"cross_kv_cache_fraction":0.3}` |
| asr | vllm | 17 | `{"max_num_seqs":128,"max_num_batched_tokens":4096,"gpu_memory_utilization":0.95}` |
| image | diffusers | 19 | `{"compile_transformer":true}` |
| image | max | 6 | `{"device_memory_utilization":0.9}` |
| image | sglang | 20 | `{}` |
| image | trtllm | 1 | `{}` |
| image | vllm-omni | 20 | `{"attention_backend":"TORCH_SDPA"}` |
| vlm | lmdeploy | 10 | `{"max_batch_size":256,"cache_max_entry_count":0.9}` |
| vlm | max | 20 | `{}` |
| vlm | sglang | 11 | `{"mem_fraction_static":0.9,"attention_backend":"triton"}` |
| vlm | trtllm | 4 | `{"max_batch_size":256,"free_gpu_memory_fraction":0.95,"enable_chunked_prefill":true}` |
| vlm | vllm | 4 | `{"attention_backend":"FLASHINFER"}` |
