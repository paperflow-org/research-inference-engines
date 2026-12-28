

## r-1

Each program ran the same model on one NVIDIA `L40S` as one offline batch, first at its default settings and then at the best settings found in {{literal: 20}} tuning trials. The gap is the throughput of the fastest program over that of the slowest, minus one. The frozen rule counts a workload as holding when the gap is above {{literal: 20%}} at default settings and at most {{literal: 20%}} after tuning. Intervals are {{literal: 95%}} CI over rounds. The first chart shows the measured gaps on a log scale with the threshold drawn in; their intervals are given below.

### What the rule tested

In text processing the gap was {{cell:P-001#text@gap_default}} (CI {{cell:P-001#text@gap_default_low}} to {{cell:P-001#text@gap_default_high}}) at default settings and {{cell:P-001#text@gap_tuned}} (CI {{cell:P-001#text@gap_tuned_low}} to {{cell:P-001#text@gap_tuned_high}}) after tuning, over {{cell:P-001#text@rounds_tuned}} rounds. Tuning widened it: vLLM went from {{cell:P-003#text|vllm@throughput_default}} to {{cell:P-003#text|vllm@throughput_tuned}} output tokens per second, while TensorRT-LLM did not gain.

In speech recognition the gap was {{cell:P-001#asr@gap_default}} (CI {{cell:P-001#asr@gap_default_low}} to {{cell:P-001#asr@gap_default_high}}, {{cell:P-001#asr@rounds_default}} rounds) at default settings and {{cell:P-001#asr@gap_tuned}} (CI {{cell:P-001#asr@gap_tuned_low}} to {{cell:P-001#asr@gap_tuned_high}}, {{cell:P-001#asr@rounds_tuned}} rounds) after tuning.

In image generation the gap was {{cell:P-001#image@gap_default}} (CI {{cell:P-001#image@gap_default_low}} to {{cell:P-001#image@gap_default_high}}) at default settings and {{cell:P-001#image@gap_tuned}} (CI {{cell:P-001#image@gap_tuned_low}} to {{cell:P-001#image@gap_tuned_high}}) after tuning, over {{cell:P-001#image@rounds_tuned}} rounds. The default interval crosses the threshold. The workload still fails because the lower bound after tuning is above it, though not by much.

In image understanding the gap was {{cell:P-001#vlm@gap_default}} (CI {{cell:P-001#vlm@gap_default_low}} to {{cell:P-001#vlm@gap_default_high}}) at default settings and {{cell:P-001#vlm@gap_tuned}} (CI {{cell:P-001#vlm@gap_tuned_low}} to {{cell:P-001#vlm@gap_tuned_high}}) after tuning, over {{cell:P-001#vlm@rounds_tuned}} rounds.

No workload holds and every one fails, which under the rule refutes H-001.

### Runs that failed

SGLang failed {{cell:P-003#asr|sglang@failed_runs}} speech runs and MAX failed {{cell:P-003#vlm|max@failed_runs}} image understanding runs. The rule does not say how a failed run counts, so the ratios above use the rounds in which both the fastest and the slowest program succeeded.

The SGLang runs timed out because the test script opened more connections at once than the node queues. A check after the rounds capped the requests in flight: the timeouts stopped, but SGLang was not faster, so the burst does not explain its low speed. The cause of the MAX failures is not known.

Leaving SGLang out, the speech gap is {{cell:P-001#asr@rest_default}} at default settings and {{cell:P-001#asr@rest_tuned}} (CI {{cell:P-001#asr@rest_tuned_low}} to {{cell:P-001#asr@rest_tuned_high}}) after tuning. Leaving MAX out, the image understanding gap is {{cell:P-001#vlm@rest_default}} at default settings and {{cell:P-001#vlm@rest_tuned}} (CI {{cell:P-001#vlm@rest_tuned_low}} to {{cell:P-001#vlm@rest_tuned_high}}) after tuning. Both workloads fail either way.

### Which programs were fast

This part was not in the frozen rule and only describes the runs. After tuning, vLLM was the fastest in text processing, speech recognition and image understanding, and TensorRT-LLM in image generation. The second chart and the table give each program's speed as a share of the fastest one in the same workload.

SGLang came close to vLLM in image understanding, at {{cell:P-003#vlm|sglang@share_tuned}} of its speed, and was far behind in speech recognition, at {{cell:P-003#asr|sglang@share_tuned}}. The leading image generators are closer together than some programs' own spread between rounds, so their order is not settled. Settings picked on the smaller tuning set did not always carry over: LMDeploy understood images at {{cell:P-003#vlm|lmdeploy@throughput_default}} output tokens per second at default settings and {{cell:P-003#vlm|lmdeploy@throughput_tuned}} tuned.

### What this does not show

The result covers one `L40S`, one model per workload and the software versions recorded in D-002, with short `GSM8K` questions and short LibriSpeech recordings. It says nothing about online serving, where requests arrive over time, or about llama.cpp. Each program was used through its own batch interface, some in process and some over HTTP, and the gaps include what that interface costs.
