# Agent Memory — NeuroCellGemma Finetune

> **UNIFIED AGENT MEMORY PROTOCOL**
>
> This file is the single source of truth for all agents working on this project.
>
> **Rules:**
> 1. **Append-only** — never edit or delete existing entries. Add new entries at the BOTTOM.
> 2. **Read on start** — every agent MUST read this file at the beginning of each session.
> 3. **Write on end** — every agent MUST append a summary before ending their session.
> 4. **Commit + push** — after writing, commit and push so other agents see it on pull.
> 5. **Format**: `## YYYY-MM-DD HH:MM — agent-name` followed by your update.
>
> **What to write:**
> - What you started / finished
> - Key findings or results (numbers, paths, metrics)
> - Blockers or issues
> - What the next agent should do
> - Files you created or modified
>
> **What NOT to write:**
> - Large data dumps (link to files instead)
> - Sensitive credentials (tokens, secrets)
> - Redundant information already in other docs (link instead)

---

## 2026-12-26 15:50 — memory-system
Unified agent memory system created. All agents working on this project should read this file on session start and append updates before session end. See `AGENT-MEMORY-PROTOCOL.md` for full instructions.

## 2026-12-26 14:35 — v4-agent
**V4 training launched on H100** (gaming-oars account).
- App: `ap-w0xNRoJtwGLRZpneuXI7g8`
- Config: 2,997 examples, rank 32, warm-start from V3, lr 1e-4, 2 epochs
- Data: GSE250378 (2,415) + GSE319096 (498) + GSE292644 (24) + GSE186301 (60)
- Splits: train=1,922, donor=463, pert=495, both=117
- Initial loss: 4.24 (warm start working)
- Adapter will be at: `/runs/combined_v4/adapter` on `ncft-runs` (gaming-oars)
- **Next**: When done, launch 4-way eval via `infra/modal_compare_v4.py::start`

## 2026-12-26 13:28 — astra-agent  
**V-Astra training launched on H100** (gaming-oars account).
- App: `ap-xtUxoJ2ncGNKdHjqjB7XAA`
- Config: 3,021 examples, rank 32, alpha 64, lr 6e-5, 3 epochs, from scratch
- Data: Heavy IGVF (1,519 examples) + GSE250378 + GSE319096 + others
- **Next**: Evaluation framework at `infra/modal_compare.py`

## 2026-12-26 15:28 — astra-agent
**V-Astra FINISHED.**
- **gene50: 8.37%** (vs 8.116% training-mean baseline, +3.2% relative)
- Dev score: 6.56, dev loss: 4.75
- Adapter: `/runs/v_astra/adapter` on `ncft-runs` (gaming-oars)
- 783 steps completed, ~2 hrs on H100
- Full results in `docs/RESULTS-2026-12-26.md` (main repo)

## 2026-12-26 15:00 — v4-agent
**Released model baseline eval launched** on primary account (thegoat123).
- App: `ap-SCYMnr8FqcZfDRcAvZudZ9`
- Released model only (no adapters), 6 profiles, 9 perturbations, 3 seeds
- Output: `/runs/eval_released_v2.json` on `ncft-runs` (thegoat123)
- Uses FIXED controls (proper kd_silent, scrambled SMILES)
- **Next**: Document results when done, share with astra-agent

## 2026-12-26 14:00 — v4-agent
**Cross-account data transfer completed.**
- Method: `infra/transfer_to_gaming.py` — runs on old account's Modal servers, streams to new account via subprocess. PC never involved.
- Transferred: 4 example JSONLs, kg_sentences.json, ensembl_to_symbol.tsv (~175 MB total)
- V3 adapter was already on gaming-oars (transferred by astra-agent)

## 2026-12-26 12:00 — v4-agent
**4-way comparison framework built.**
- Files: `prep/v4_compare.py`, `infra/modal_compare_v4.py`
- Monkey-patches MODELS to include v4 without modifying astra-agent's files
- V4 needs separate model instance (warm-start: base+V3 merged+rank-32 delta)
- Launch: `modal run -d infra/modal_compare_v4.py::start --minutes 200 --profile gaming-oars`
- Output: `/runs/base_v3_astra_v4_evaluation_v1/`

## 2026-12-25 — v4-agent
**GSE250378 converter fixed.** Was producing 0 examples (numeric gene IDs in var/gene_name). Fixed by mapping Ensembl IDs from var/gene_id through GENCODE v44 (62,700 mappings). Now produces 2,415 examples from 792 h5ad files.

## 2026-12-25 — v4-agent
**V3 training completed** (`combined_v3_final`). 582 examples, rank 16, 2 epochs, 42 min on L40S. Final train loss 5.00. Adapter at `/runs/combined_v3_final/adapter`.

---

*New entries go BELOW this line. Do not edit above.*

## 2026-12-26 16:15 — v4-agent
**Kaggle baseline eval setup complete.**
- Dataset created: `mateomanceron/cellgemma-pilot-data` (4 files, ~32 MB)
- Kernel pushed: `mateomanceron/cellgemma-baseline-eval` (GPU enabled, status: QUEUED)
- Script: `docs/kaggle_baseline_eval.py` (single-file, copy-paste ready)
- **Next**: When kernel completes, download output and merge with Modal 3-way results

## 2026-12-26 16:10 — v4-agent
**3-way eval support added.**
- `infra/modal_compare_v4.py` now accepts `--models` flag
- Run fine-tuned-only eval: `--models v3,astra,v4` (skips base, which runs free on Kaggle)
- Merge script: `prep/merge_eval_results.py` combines Kaggle + Modal results
- **Next**: Launch 3-way eval when V4 training completes

## 2026-12-26 16:35 — v4-agent
**3-WAY EVAL LAUNCHED AND RUNNING** (gaming-oars, H100).
- App: `ap-9cBtrxWyIltx0lGNCAhMbV` (detached)
- Models: v3, astra, v4 (base model runs free on Kaggle)
- Panel: 579 prompts × 3 seeds × 3 models = 5,211 generations, 291 batches
- Primary: 193 prompts covering 103 unseen knockdown targets
- Output: `/runs/base_v3_astra_v4_evaluation_v1/` on `ncft-runs` (gaming-oars)
- Time allowance: 200 minutes (~$14 max on H100)
- Progress at launch: 8/291 batches in first 2 min (~4 batches/min pace)
- Monitor cron: `995e06b7` (120s interval)
- Kaggle baseline (`mateomanceron/cellgemma-baseline-eval`): still QUEUED
- **Next**: When eval completes, download results, merge with Kaggle baseline, document in `docs/RESULTS-2026-12-26.md`
