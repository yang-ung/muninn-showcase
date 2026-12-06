# Muninn

Muninn gives a personal AI workspace a searchable memory, so a developer can trace a project decision from a later task back to the note and run that recorded it.

![Offline Muninn terminal session saving a packing instruction and finding it by the word amber](docs/media/vault-recall.gif)

*Demo · The original CLI saves a synthetic packing instruction, then retrieves it from disk in a second command. Embeddings, reranking and model calls are disabled.*

## What It Does

Muninn lets one person assign research, writing and development work through a Korean-language web workspace or a CLI. It keeps task plans, run reports and reusable notes. This repository contains nine selected Python modules from the application. The recording shows the original CLI running locally.

**Stack.** Python 3.12, Pydantic task and note schemas, Markdown with YAML front matter, SQLite FTS5 and NumPy. FastEmbed supplies optional local retrieval models. The full application adds a Typer CLI and a FastAPI web server.

## Why I Built It

A chat transcript keeps both yesterday’s test command and today’s correction. The next development task needs the current command and a way to check where it came from. Muninn gives each note an ID, a scope and a source-run field. When one note supersedes another, a search for an old term can lead to the current decision.

## Key Features

- **Explain a search result.** Inspect the keyword rank, optional vector rank and graph path. Search considers shared notes and notes scoped to the requesting role. [Vault search](src/muninn/vault/__init__.py)
- **Review changes to memory.** Accepting a pending replacement can update two Markdown files and their index entries. Muninn journals the intended changes and checks file hashes during recovery. [Note decisions](src/muninn/note_decisions.py)
- **Validate a plan before work starts.** Tasks name their dependencies and acceptance criteria. Validation rejects duplicate IDs, missing dependencies and cycles before tasks are ordered. [Plan model](src/muninn/orchestrator/plan.py)
- **Account for model calls.** A reservation ties a request to a run, and completion can record duration, tokens, cost or an error. Bounded runs can enforce call and wall-time limits. [Call accounting](src/muninn/budget.py)

## Demo

A sample shipment needs amber sleeves. The operator saves that instruction under **Packing slip**, then searches for `amber`, a word found only in the body.

```sh
muninn note add --type knowledge --title "Packing slip" \
  --body "Use amber sleeves for the sample batch." | sed -n '1p'
muninn search amber --explain
```

The first command displays the saved note’s ID and active status. The second prints the same ID, the instruction and `fts_rank=1`. The shell filter shortens the save report on screen. The GIF replays a continuous terminal recording of a fresh local vault with one note. Its rank illustrates how to read the output. A one-note search cannot measure relevance.

## Architecture

The diagram follows the recorded commands. The CLI and run recorder belong to the full application. The vault, index-building logic and search code are included here.

```mermaid
flowchart TD
    Add["CLI · note add"] --> Run["Record note and assign run ID"]
    Run --> Vault["Validate and save note"]
    Vault --> File["Markdown file with YAML metadata"]
    File --> Index["Parse notes and hash contents"]
    Index --> DB[("SQLite · notes, full-text index, relations")]
    Query["CLI · search amber"] --> Search["Search shared and role-scoped notes"]
    DB --> Search
    Search --> Hit["Note ID, body and rank explanation"]
```

**Model boundary.** In the full application, a model can propose a plan or classify related notes. Python validates structured outputs and applies the storage rules. The recorded save and keyword search run entirely locally. [Output contracts](src/muninn/orchestrator/outputs.py) · [Vault implementation](src/muninn/vault/__init__.py)

## Technical Highlights

**Search can survive a model outage.** The vault combines keyword and vector candidate ranks using reciprocal rank fusion. If embedding fails, the vault records a warning and continues with full-text search. Once it finds a seed note, it can follow a replacement to its active successor. [Search and fallback logic](src/muninn/vault/__init__.py) · [Embedding adapter](src/muninn/vault/embed.py)

**A retry can recognize an interrupted write.** When applying a journaled decision, Muninn compares the current file with the expected before and after hashes. It can finish a partially applied change, recognize a file already updated or flag an intervening edit for review. [Decision journal](src/muninn/note_decisions.py)

## Project Status and Showcase Scope

Start with the [vault](src/muninn/vault/__init__.py) to follow the demo, then the [plan validator](src/muninn/orchestrator/plan.py) to see how work is structured. The public snapshot omits the CLI, web application, database initialization, package manifest and test suite. Running the commands above requires the full application.

The CLI recording and 47 targeted tests were run locally against the matching original. The tests covered note persistence, search, recovery, plan validation, call accounting and statistics. The model-backed retrieval tests used deterministic fixtures. Live model quality and web interactions are outside this verification.

## License and Privacy

This snapshot has no license file. The recording uses a fabricated note in an isolated local profile. Personal notes, account settings, model transcripts and runtime databases stay outside the repository.
