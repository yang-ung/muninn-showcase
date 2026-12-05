# Muninn — Personal AI agent workspace

**Portfolio source snapshot** of an independently developed personal AI workspace for long-running work across chat, CLI, research, writing, and software development.

Muninn combines a structured memory vault, dependency-aware planning, bounded execution, quality checks, and human approvals. Its private full application includes a Korean web chat and a CLI; this public repository contains selected implementation code rather than a deployable distribution.

## Design highlights

- Task plans have explicit dependencies, role assignments, acceptance criteria, and validation rules.
- A structured memory vault organizes knowledge and projects; embedding retrieval and reranking support context selection.
- Note decisions and quality schemas preserve traceability around memory updates and evaluation.
- Budget and evaluation modules are designed to bound execution and measure outcomes.

## Selected source

| Area | Source |
| --- | --- |
| Planning and task contracts | [`orchestrator/plan.py`](src/muninn/orchestrator/plan.py) |
| Memory vault | [`vault/`](src/muninn/vault/) |
| Memory decisions | [`note_decisions.py`](src/muninn/note_decisions.py) |
| Quality and output contracts | [`quality_schema.py`](src/muninn/quality_schema.py), [`orchestrator/outputs.py`](src/muninn/orchestrator/outputs.py) |
| Budget and evaluation | [`budget.py`](src/muninn/budget.py), [`evals/stats.py`](src/muninn/evals/stats.py) |

The full application integrates model backends, web and CLI workflows, worktree-based development, and approval queues. Private operational evidence, account details, runtime data, and historical commits are intentionally not included. Some source modules refer to components that are not part of this snapshot. The snapshot is not a standalone installation.

## Future direction

Evaluate model performance against consistent task, quality, and cost budgets; improve retrieval relevance and human-readable progress; and expand reliable, approval-gated development workflows.
