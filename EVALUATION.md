# Base, V3 and V Astra comparison

This is a separate, manually started evaluation. Training never schedules it. The offline checks use test predictions and a miniature Gemma model. Real CellGemma scores require the finished training run and a separately funded GPU session.

## Scope and interpretation

All three models use the same CellGemma revision, prompts, batches and seeds 0, 1 and 2. Base disables both adapters. V3 uses rank 16 and Astra uses rank 32. Sampling uses bf16, temperature 0.7 and a ceiling of 2,200 new tokens. It stops early when enough complete, distinct signed genes have been generated.

| Panel | Prompts | Interpretation |
| --- | ---: | --- |
| Withheld target | 356 | 240 full responses and 116 residuals |
| Withheld donor | 31 | 23 full responses and 8 residuals |
| Withheld replicate | 106 | 68 full responses and 38 residuals |
| Withheld target and unit | 32 | 26 full responses and 6 residuals |
| Six-profile pilot | 54 | Nine perturbations or controls per profile |

The 525 measured prompts cover seven studies. Some measure two representations of the same experiment. They are scored separately. The 579 prompts produce 5,211 generations across models and seeds. The pilot has no matched measurements. The IFNG marker panel there is a sanity check. The measured panel separately scores IFNG, LPS plus IFNG and TNF. Independent CHD8 and valproate organoid benchmarks are unavailable in this build. CHD8 is an Astra development target and SCN2A is a training target.

**Primary metric.** Restrict to 193 full-response knockdown prompts covering 103 targets absent from both adapters' training labels. Preserve the first valid sign per gene, in order. Intersect the top 50 signed predictions with the measured top 50 and divide by 50 even for short generations. Average seeds and contexts within each target, then weight targets equally. The study-specific training-mean baseline scores 8.116% here. Report Astra's paired differences against that baseline, base and V3 with 4,000 bootstrap resamples over targets. Those intervals do not capture donor or training-run uncertainty.

**Specificity.** Check whether each prediction matches its own measured response better than another target on the identical source profile. Review agreement across seeds, overlap between distinct perturbations, silent-gene and scrambled-drug controls, short lists and malformed words. Higher measured precision with preserved specificity supports improvement. A gain that disappears against the training mean, a difference interval crossing zero, or worse specificity warrants caution. The donor and replicate splits were built for Astra. V3 may have seen those backgrounds or targets. Secondary breakdowns flag overlap with V3 training. Global prompts predict residuals relative to the training mean.

## Offline verification

Run from the nested fine-tuning repository with Python 3.12, pytest and the project dependencies. The full check uses the local pinned tokenizer snapshot under the parent project's `.cache/hf`, the ignored `runs/v_astra/examples.jsonl.gz` and `data/processed/pilot_v2` fixtures. It needs no GPU or Modal account.

```bash
PYTHONPATH=../src:. HF_HUB_OFFLINE=1 ASTRA_FULL_CHECK=1 python -m pytest -q tests/test_astra_compare.py
```

This checks all prompts, scoring with known answers, replay of all 291 matched batches, interrupted writes, changed inputs, corruption, simulated GPU memory exhaustion and adapter switching on a small CPU model. Synthetic outputs live only under pytest's temporary directory.

## Paid run and recovery

Only after a separate evaluation budget is available, run one session at a time from this directory. The example requests a 120-minute session. The service may also charge for image preparation, startup, the coordinator and storage. This is a time allowance, not a dollar cap or an estimate of total runtime.

```bash
modal run -d infra/modal_compare.py::start --minutes 120 --profile gaming-oars
```

The command stages the local pilot files with the evaluation code. The CPU coordinator requires a finished training history, validates the selected checkpoint, model configuration, V3 digest, dataset, pilot and prompt layout, and checks for changed inputs before requesting one H100. Each invocation accepts 5 to 240 minutes. It reserves 90 seconds for shutdown. No automatic retries are configured.

Every matched batch contains all three models at one seed. On GPU memory exhaustion the worker halves the batch and repeats all three models. A stop during a batch can lose that batch's work. When the previous app has stopped, repeat the same command with unchanged inputs and code to reuse committed batches. Do not start simultaneous copies. If a checksum fails, inspect the affected file before recovery. Never combine shards from different checkpoints.

Files are on `ncft-runs` under `/base_v3_astra_evaluation_v1`. A successful Modal exit can mean the time window ended. **Only a complete evaluation.json marks a finished comparison.**

```bash
modal volume ls ncft-runs /base_v3_astra_evaluation_v1 --profile gaming-oars
modal volume get ncft-runs /base_v3_astra_evaluation_v1/summary.md - --profile gaming-oars
```

The directory contains the run manifest, checksummed batches, `summary.md`, `target_precision.csv`, `generations.jsonl` and `evaluation.json`. The JSON report includes both top-50 and top-500 pilot results. Keep the data and reports out of Git.
