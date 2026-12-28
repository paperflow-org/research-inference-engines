

## r-1

Each program ran the same model on one NVIDIA `L40S` as one offline batch, first at its default settings and then at the best settings found in {{literal: 20}} tuning trials. The gap is the throughput of the fastest program over that of the slowest, minus one. The frozen rule counts a workload as holding when the gap is above {{literal: 20%}} at default settings and at most {{literal: 20%}} after tuning. Intervals are {{literal: 95%}} CI over rounds. The figure shows the gaps and their intervals on a log scale, with the threshold drawn in.

### What the rule tested

In text processing the gap was {{cell:P-001#text@gap_default}} (CI {{cell:P-001#text@gap_default_low}} to {{cell:P-001#text@gap_default_high}}) at default settings and {{cell:P-001#text@gap_tuned}} (CI {{cell:P-001#text@gap_tuned_low}} to {{cell:P-001#text@gap_tuned_high}}) after tuning, over {{cell:P-001#text@rounds_tuned}} rounds. Tuning widened it: vLLM went from {{cell:P-003#text|vllm@throughput_default}} to {{cell:P-003#text|vllm@throughput_tuned}} output tokens per second, while TensorRT-LLM did not gain.

In speech recognition the gap was {{cell:P-001#asr@gap_default}} (CI {{cell:P-001#asr@gap_default_low}} to {{cell:P-001#asr@gap_default_high}}, {{cell:P-001#asr@rounds_default}} rounds) at default settings and {{cell:P-001#asr@gap_tuned}} (CI {{cell:P-001#asr@gap_tuned_low}} to {{cell:P-001#asr@gap_tuned_high}}, {{cell:P-001#asr@rounds_tuned}} rounds) after tuning.

In image generation the gap was {{cell:P-001#image@gap_default}} (CI {{cell:P-001#image@gap_default_low}} to {{cell:P-001#image@gap_default_high}}) at default settings and {{cell:P-001#image@gap_tuned}} (CI {{cell:P-001#image@gap_tuned_low}} to {{cell:P-001#image@gap_tuned_high}}) after tuning, over {{cell:P-001#image@rounds_tuned}} rounds. The default interval crosses the threshold. The workload still fails because the lower bound after tuning is above it, though not by much.

In image understanding the gap was {{cell:P-001#vlm@gap_default}} (CI {{cell:P-001#vlm@gap_default_low}} to {{cell:P-001#vlm@gap_default_high}}) at default settings and {{cell:P-001#vlm@gap_tuned}} (CI {{cell:P-001#vlm@gap_tuned_low}} to {{cell:P-001#vlm@gap_tuned_high}}) after tuning, over {{cell:P-001#vlm@rounds_tuned}} rounds.

Almost all of the image understanding gap comes from MAX. The quality margin for that workload was widened from {{literal: 1}} point to {{literal: 5}} after the first accuracies had been seen. At the first margin MAX and two other configurations are left out, and the gaps are {{cell:P-005#vlm|first-margin@gap_default}} (CI {{cell:P-005#vlm|first-margin@gap_default_low}} to {{cell:P-005#vlm|first-margin@gap_default_high}}) at default settings and {{cell:P-005#vlm|first-margin@gap_tuned}} (CI {{cell:P-005#vlm|first-margin@gap_tuned_low}} to {{cell:P-005#vlm|first-margin@gap_tuned_high}}) after tuning.

No workload holds and every one fails, which under the rule refutes H-001.

### How far the result holds

These checks were chosen after the results and a review of the paper were known. They do not change the verdict, and the table below lists every reading.

Reply lengths hardly differed, so measuring job time instead of output tokens per second changes little: the tuned gap is {{cell:P-005#text|job-time@gap_tuned}} in text processing and {{cell:P-005#vlm|job-time@gap_tuned}} in image understanding.

The rule takes the fastest and the slowest program from the same rounds that give the gap, which favours a large gap. Widening each interval for every pair of programs is deliberately strict. Text processing and image understanding stay above the threshold. Image generation becomes undecided, with a tuned lower bound of {{cell:P-005#image|extreme-pair@gap_tuned_low}}. Speech also becomes undecided, only because tuned speech has {{cell:P-001#asr@rounds_tuned}} shared rounds; without SGLang the widened interval is {{cell:P-005#asr|extreme-pair-without-failed@gap_tuned_low}} to {{cell:P-005#asr|extreme-pair-without-failed@gap_tuned_high}}. Image understanding without MAX also becomes undecided, with a tuned lower bound of {{cell:P-005#vlm|extreme-pair-without-failed@gap_tuned_low}}.

### Runs that failed

SGLang failed {{cell:P-003#asr|sglang@failed_runs}} speech runs and MAX failed {{cell:P-003#vlm|max@failed_runs}} image understanding runs. The rule does not say how a failed run counts, so the ratios above use the rounds in which both the fastest and the slowest program succeeded.

The SGLang runs timed out because the test script opened more connections at once than the node queues. A check after the rounds capped the requests in flight at {{literal: 256}}. All {{cell:P-008#sglang|256@runs}} capped runs succeeded, in {{cell:P-008#sglang|256@run_s_low}} to {{cell:P-008#sglang|256@run_s_high}} seconds. Of {{cell:P-008#sglang|0@runs}} runs with every request at once, one failed and the other took {{cell:P-008#sglang|0@run_s_low}} seconds. The burst therefore does not explain SGLang's low speed. MAX did not fail in the diagnosis runs, so the cause of its failures is not known.

Leaving SGLang out, the speech gap is {{cell:P-001#asr@rest_default}} at default settings and {{cell:P-001#asr@rest_tuned}} (CI {{cell:P-001#asr@rest_tuned_low}} to {{cell:P-001#asr@rest_tuned_high}}) after tuning. Leaving MAX out, the image understanding gap is {{cell:P-001#vlm@rest_default}} at default settings and {{cell:P-001#vlm@rest_tuned}} (CI {{cell:P-001#vlm@rest_tuned_low}} to {{cell:P-001#vlm@rest_tuned_high}}) after tuning. Both workloads fail either way.

### What this does not show

The result covers one `L40S`, one model per workload and the software versions recorded in D-002, with short `GSM8K` questions and short LibriSpeech recordings. It says nothing about online serving, where requests arrive over time, or about llama.cpp. Each program was used through its own batch interface, some in process and some over HTTP, and the gaps include what that interface costs. The programs were not profiled, so the study does not say why they differ. Each had one random search per workload, so the result is about the configurations drawn.

## r-2

Each time is how long a program took to finish a workload's whole set of inputs: the geometric mean over its successful rounds, without model loading and warm-up. A program is compared with the fastest one under the same setting, default with default and tuned with tuned. The figure shows both, and the table gives the numbers. This comparison was not part of the frozen rule; it describes these runs.

### Fastest at each setting

In text processing, {{cell:P-004#text|vllm@inputs}} questions, the fastest was SGLang at default settings, at {{cell:P-009#text|sglang@default_s}} seconds, and vLLM after tuning, at {{cell:P-009#text|vllm@tuned_s}} seconds. TensorRT-LLM was the slowest, at {{cell:P-009#text|trtllm@default_times}} times the fastest at default settings and {{cell:P-009#text|trtllm@tuned_times}} times after tuning.

In speech recognition, {{cell:P-004#asr|vllm@inputs}} recordings, vLLM was fastest both times: {{cell:P-009#asr|vllm@default_s}} seconds at default settings and {{cell:P-009#asr|vllm@tuned_s}} seconds tuned. TensorRT-LLM was close behind. SGLang was the slowest, at {{cell:P-009#asr|sglang@default_times}} and {{cell:P-009#asr|sglang@tuned_times}} times the fastest.

In image generation, {{cell:P-004#image|trtllm@inputs}} images, SGLang and TensorRT-LLM are level. At default settings SGLang took {{cell:P-009#image|sglang@default_s}} seconds and TensorRT-LLM {{cell:P-009#image|trtllm@default_s}}. The tuning search picked the default for both, so their tuned runs time the same configurations again: TensorRT-LLM took {{cell:P-009#image|trtllm@tuned_s}} seconds and SGLang {{cell:P-009#image|sglang@tuned_s}}. SGLang's two figures differ by run-to-run spread alone, and TensorRT-LLM is the steadier of the two.

In image understanding, {{cell:P-004#vlm|vllm@inputs}} questions, vLLM was fastest both times: {{cell:P-009#vlm|vllm@default_s}} seconds at default settings and {{cell:P-009#vlm|vllm@tuned_s}} seconds tuned, with SGLang close behind. MAX was the slowest, at {{cell:P-009#vlm|max@default_times}} and {{cell:P-009#vlm|max@tuned_times}} times the fastest.

### What tuning changed

Tuning cut vLLM's text processing time from {{cell:P-009#text|vllm@default_s}} to {{cell:P-009#text|vllm@tuned_s}} seconds, LMDeploy's from {{cell:P-009#text|lmdeploy@default_s}} to {{cell:P-009#text|lmdeploy@tuned_s}} and diffusers' image generation time from {{cell:P-009#image|diffusers@default_s}} to {{cell:P-009#image|diffusers@tuned_s}}. Some settings picked on the smaller tuning set were slower on the measured inputs than the default, as for LMDeploy in image understanding, {{cell:P-009#vlm|lmdeploy@tuned_s}} against {{cell:P-009#vlm|lmdeploy@default_s}} seconds.

### With model loading

The times above leave out loading the model, which matters for a small job. In text processing LMDeploy loaded in {{cell:P-009#text|lmdeploy@load_s}} seconds and vLLM in {{cell:P-009#text|vllm@load_s}}, so a job that loads the model each time would finish sooner on LMDeploy. In image generation diffusers loaded in {{cell:P-009#image|diffusers@load_s}} seconds against {{cell:P-009#image|trtllm@load_s}} for TensorRT-LLM. Loading times varied widely between runs on the shared cluster.
