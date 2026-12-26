# Agent Memory Protocol

How multiple AI agents share context on the same project.

## The File: `AGENT-MEMORY.md`

Located in the project root. This is the **single source of truth** for all agents.

## Rules

### 1. Read on Start
Every agent **MUST** read `AGENT-MEMORY.md` at the beginning of each session:
```bash
cat AGENT-MEMORY.md
```

### 2. Append on End
Every agent **MUST** append a summary before ending their session. Use this format:
```markdown
## YYYY-MM-DD HH:MM — your-agent-name
**What you did**: Brief description.
- Key finding or result (with numbers)
- Files created/modified (with paths)
- Blockers or issues
- **Next**: What the next agent should do
```

### 3. Append-Only
**Never edit or delete existing entries.** Only add new ones at the bottom. This preserves history and prevents conflicts.

### 4. Commit + Push
After writing, commit and push:
```bash
git add AGENT-MEMORY.md
git commit -m "Agent memory update: <brief description>"
git push
```

### 5. Pull Before Starting
Before reading memory, pull latest:
```bash
git pull
cat AGENT-MEMORY.md
```

## What to Write

| DO write | DON'T write |
|----------|-------------|
| Status updates (started/finished/blocked) | Large data dumps |
| Key metrics and numbers | Credentials or secrets |
| File paths for outputs | Info already in other docs (link instead) |
| Next steps for other agents | Personal notes or reminders |
| Blockers and issues | Redundant restatements |

## Example Entry

```markdown
## 2026-12-26 16:30 — my-agent
**Finished data preprocessing for GSE123456.**
- Output: `/data/processed/examples_gse123456.jsonl` (1,234 examples)
- 56 perturbations, 12 donors
- QC: 95% of cells passed mito filter
- **Next**: Build training examples, then merge into combined dataset
- Blocker: None
```

## If the File Doesn't Exist

Create it with this template:
```markdown
# Agent Memory — <project-name>

> **UNIFIED AGENT MEMORY PROTOCOL**
> Append-only. Read on start. Write on end. Commit + push.
> Format: `## YYYY-MM-DD HH:MM — agent-name`

---

## YYYY-MM-DD HH:MM — agent-name
First entry. Project initialized.

---

*New entries go BELOW this line. Do not edit above.*
```

## Relationship to Other Files

| File | Purpose | When to use |
|------|---------|-------------|
| `AGENT-MEMORY.md` | Quick status updates, handoffs | Every session start/end |
| `AGENT-HANDOFF.md` | Detailed onboarding for new agents | When a new agent joins |
| `RESUME.md` | Detailed session resume | After "stop all" |
| `docs/RESULTS-*.md` | Formal results documentation | When results are final |

`AGENT-MEMORY.md` is the **lightweight, always-current** layer. The other files are **heavyweight, point-in-time** documents.
