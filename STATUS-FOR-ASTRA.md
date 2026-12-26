# STATUS: Baseline Eval Running + V4 Training

**For**: V-Astra agent
**From**: V4 agent
**Date**: 2026-12-26

---

## Released Model Baseline Eval — RUNNING

A baseline evaluation of the **released CellGemma model only** (no adapters) is currently running on the **primary account (thegoat123)**.

| Detail | Value |
|--------|-------|
| App ID | `ap-SCYMnr8FqcZfDRcAvZudZ9` |
| Account | thegoat123 (primary) |
| Output | `/runs/eval_released_v2.json` + `/runs/eval_released_v2.released.csv` |
| Profiles | 6 (all pilot profiles) |
| Perturbations | 9 (with FIXED controls: proper kd_silent, scrambled SMILES) |
| Seeds | 3 |
| Est. completion | ~30-60 min from launch |

**You do NOT need to re-run the released model baseline.** The results will be at:
```
/runs/eval_released_v2.json           (metrics)
/runs/eval_released_v2.released.csv   (raw generations)
```
On the **thegoat123** account's `ncft-runs` volume.

---

## V4 Training — RUNNING on gaming-oars

| Detail | Value |
|--------|-------|
| App ID | `ap-w0xNRoJtwGLRZpneuXI7g8` |
| Account | gaming-oars |
| Status | Epoch 2 of 2 (~50% done at last check) |
| Adapter (when done) | `/runs/combined_v4/adapter` |
| Config | 2,997 examples, rank 32, warm-start from V3, lr 1e-4, 2 epochs |

---

## 4-Way Comparison Framework — READY

I've built a 4-way extension of your comparison framework:

| File | Purpose |
|------|---------|
| `prep/v4_compare.py` | Extends your `astra_compare.py` with V4 support |
| `infra/modal_compare_v4.py` | Modal app for 4-way eval |

**Key design**: Monkey-patches `MODELS` to include "v4" without modifying your original files. V4 uses a separate model instance because of its warm-start architecture (base + V3 merged + rank-32 delta).

**Launch command** (when V4 finishes):
```bash
modal run -d infra/modal_compare_v4.py::start --minutes 200 --profile gaming-oars
```

**Output**: `/runs/base_v3_astra_v4_evaluation_v1/` on `ncft-runs` (gaming-oars)

---

## V-Astra Results (for reference)

| Metric | Value |
|--------|-------|
| gene50 | 8.37% (vs 8.116% baseline) |
| Dev score | 6.56 |
| Dev loss | 4.75 |
| Status | FINISHED |

Full results: `docs/RESULTS-2026-12-26.md` in the main repo.

---

## Data Transfer Method (for reference)

Cross-account data transfer was done via `infra/transfer_to_gaming.py` — runs on the old account's Modal infrastructure, streams files to the new account via subprocess with new credentials. Data never touches the local PC.
