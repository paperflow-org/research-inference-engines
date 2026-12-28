## ps-1

People who run a model as a batch job can choose among several inference programs, and published comparisons disagree about how much the choice matters once each program is tuned. We fixed a decision rule in advance and measured throughput on one NVIDIA `L40S` for text processing, speech recognition, image generation and image understanding, with every program at its default settings and again after an equal tuning budget. In none of the four workloads did tuning bring the gap between the fastest and the slowest program down to {{literal: 20%}}. After tuning the gap was {{cell:inf:P-001#text@gap_tuned}} in text processing, {{cell:inf:P-001#asr@gap_tuned}} in speech recognition, {{cell:inf:P-001#image@gap_tuned}} in image generation and {{cell:inf:P-001#vlm@gap_tuned}} in image understanding. Some speech and image understanding runs failed; without the programs that failed, the gaps in those workloads are {{cell:inf:P-001#asr@rest_tuned}} and {{cell:inf:P-001#vlm@rest_tuned}}, still above the threshold.

## ps-2

An inference program loads a model and runs it on a set of inputs. For the same weights on the same card, programs differ in how they batch requests, schedule work and use memory. A user with a fixed pile of inputs mostly cares how long the pile takes.

Comparisons made at default settings leave open whether a slow program is slow by design or only badly configured. Tuning can change one program's throughput substantially {{cite:inf:S-002}} {{cite:inf:S-007}}, and engine configuration has been reported to outweigh engine choice {{cite:inf:S-001}}. A comparison on one `L40S` found a lead between programs without tuning any of them {{cite:inf:S-005}}.

We ask one question per workload: does an equal tuning budget close the gap between programs? The hypothesis, registered before any data was collected, said that the gap is above {{literal: 20%}} at default settings and at most {{literal: 20%}} after tuning in all four workloads. The data refute it.

## ps-3

Closest to this study, vLLM and TensorRT-LLM have been compared on one `L40S` at default settings, with tuning done only on an `H100` and one measurement per cell {{cite:inf:S-001}}. Another comparison ran vLLM, SGLang and TensorRT-LLM on one `L40S` with equal cache budgets, single runs and different weights for one engine {{cite:inf:S-005}}. Tuning gains have been measured against each engine's own default for vLLM and SGLang on a DGX Spark {{cite:inf:S-002}}, and vLLM and TensorRT-LLM have been tuned automatically for latency objectives on other cards {{cite:inf:S-007}}.

Other work compares programs on other hardware or in a single workload: serving frameworks on smaller cards {{cite:inf:S-006}}, offline batches on one `H100` with hand-set configurations {{cite:inf:S-011}}, a batch scheduler against vLLM and SGLang {{cite:inf:S-012}}, speech recognition without tuning {{cite:inf:S-013}} and image generation with pinned flags {{cite:inf:S-014}}. Programs that serve the same weights can also give different outputs {{cite:inf:S-003}}, which is why we compare output quality before speed.

The searches recorded with the study found no comparison that covers these four workloads on an `L40S` with the same tuning budget for every program and repeated runs. That comparison is what this paper adds.

## ps-4

**Card and workloads.** Every run used one NVIDIA `L40S` in a shared cluster, one program per process. The workloads were text processing on `GSM8K` questions, speech recognition on LibriSpeech recordings, image generation from PartiPrompts prompts and image understanding on MMMU questions. The table below lists the programs, versions, models, precision and number of inputs.

**Submission.** All inputs exist when a run starts, and a program that queues requests itself receives all of them at once. Throughput is work divided by the wall-clock time from the first input handed over to the last output returned; model loading and warm-up are not counted. Work is output tokens for text and image understanding, seconds of audio for speech and images for image generation. Most programs were called in process. MAX, and SGLang for speech, were called through their HTTP servers.

**Tuning.** Each program had {{literal: 20}} trials per workload on inputs separate from the measured ones: the default configuration and random draws from a search space written down beforehand. Tuning could change batching, scheduling, memory use, the attention implementation and compilation. It could not change weights or precision or skip computation, so quantization and speculative decoding were out. The tuned configuration was the trial with the highest throughput among those whose output quality was close enough to the best default.

**Rounds and rule.** Each workload ran for {{literal: 5}} rounds, each program at its default and its tuned configuration, in an order shuffled with the round number. The gap is the geometric mean over rounds of the ratio between the fastest and the slowest program, minus one, with a {{literal: 95%}} t interval. A workload holds when the lower bound of the default gap is above {{literal: 20%}} and the upper bound of the tuned gap is at most {{literal: 20%}}. It fails when the default gap is at most {{literal: 20%}} or the tuned gap is above it, judged on the interval. The rule and the search spaces were fixed before data collection. Three settings changed while tuning trials were running and before any timed run, each logged in the rule files: a length limit for speech recordings, the settings MAX needs to run image understanding and a wider quality margin for image understanding. Trials affected by the speech limit were run again.

## ps-6

**Where the gap comes from.** In speech recognition and image understanding the differences between programs are much larger than anything tuning changed within one program. vLLM's tuned speech throughput, {{cell:inf:P-003#asr|vllm@throughput_tuned}} seconds of audio per second, is close to its default {{cell:inf:P-003#asr|vllm@throughput_default}}, while faster-whisper stayed at {{cell:inf:P-003#asr|faster-whisper@throughput_tuned}} after tuning. SGLang offers speech recognition only through its server, and it was the slowest there.

**Where tuning mattered.** In text processing tuning raised the gap, because vLLM and LMDeploy gained and TensorRT-LLM did not. vLLM went from {{cell:inf:P-003#text|vllm@throughput_default}} to {{cell:inf:P-003#text|vllm@throughput_tuned}} output tokens per second and LMDeploy from {{cell:inf:P-003#text|lmdeploy@throughput_default}} to {{cell:inf:P-003#text|lmdeploy@throughput_tuned}}. A result that one engine setting can move throughput by more than the choice of engine does {{cite:inf:S-001}} rested on speculative decoding, which our rule excluded, so these data do not speak to it.

**Tuning did not always transfer.** A configuration picked on the tuning inputs could be slower than the default on the measured set, as for LMDeploy in image understanding. Anyone tuning a batch job should check the chosen settings on inputs of the size and kind they will run.

**The client is part of the measurement.** Handing over every input at once, as the rule requires, made SGLang's speech runs time out when the number of connections exceeded what the node queues. A cap on requests in flight stopped the timeouts in a later check without making SGLang faster. Client-side effects of this kind are a known hazard in benchmarks of inference systems {{cite:inf:S-004}}.

## ps-7

The results cover one `L40S`, one model per workload and one version of each program. Text inputs are short arithmetic questions, so the text result is mostly about decoding, and the speech recordings are short. The study says nothing about online serving, where requests arrive over time, about llama.cpp, or about other cards.

Some runs failed: SGLang {{cell:inf:P-003#asr|sglang@failed_runs}} times in speech recognition and MAX {{cell:inf:P-003#vlm|max@failed_runs}} times in image understanding. The cause of the MAX failures, an HTTP request timeout, is not known. The rule did not say how to treat a failed run; we decided after seeing the data to compare the rounds in which both the fastest and the slowest program succeeded. For tuned speech that leaves {{cell:inf:P-001#asr@rounds_tuned}} rounds, so its interval is weak. The outcome of every workload is the same with a quantile matched to the rounds used and without the programs that failed.

Image generation is the least stable result. Its default interval reaches below the threshold, and its tuned lower bound, {{cell:inf:P-001#image@gap_tuned_low}}, is only a little above it. Throughput there varied between rounds, and one round in each of two workloads ran on a second node. The node is recorded with every run.

The tuning budget was small relative to the size of some search spaces, so a longer search could narrow a gap. The sources cited were recorded for this study, and not all of them have been verified by reading the full document.

## ps-8

On one `L40S`, for four batch workloads, the program used to run a model still changed throughput by more than the threshold set in advance after each program had been tuned equally. For speech recognition and image understanding the differences were several-fold. Someone with a batch job on this card should try a few programs on a sample of their own inputs, because tuning one program does not stand in for that comparison.
