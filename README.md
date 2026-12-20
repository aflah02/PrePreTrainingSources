# PrePreTrainingSources

Standalone data generators for pre-pretraining experiments. Each file runs independently
with Python 3.9+. The A–D generators use only the standard library; the NCA baseline
requires NumPy. No model, network access, shared helper module or external dataset
is needed for the default synthetic modes.

## Run

```bash
python A_transactional_state/sqlite_transactions.py \
  --num-samples 10000 --min-depth 2 --max-depth 20 --width 6 \
  --seed 42 --output transactions.jsonl
```

All A–D scripts support:

- `--num-samples`: number of documents (default 100).
- `--min-depth`, `--max-depth`: inclusive uniform range (default 1–8).
  Set both to the same value for a fixed-depth dataset. Run separate ranges for a curriculum.
- `--seed`: reproducible random generation for a given input and Python version (default 42).
- `--output`: JSONL file path; default `-` streams to stdout. Existing output files are overwritten.
- `--help`: all options, including `--width` where applicable.

Each line is one independent training document:

```json
{"source":"example_generator","depth":3,"text":"INPUT ...\nSTEP ...\nOUTPUT ..."}
```

Use the **text** field for next-token training; the other fields are metadata for filtering.
Depth measures a different kind of complexity in each source, not a standardized
difficulty or token count. Choose ranges and tokenize the actual output before mixing
sources at matched token budgets. The seed controls sampling, not held-out splits;
reserve distinct depth ranges, generators or input repositories/pages for evaluation.

## Generators

| Directory | File | What depth means | Data |
|---|---|---|---|
| A_transactional_state | sqlite_transactions.py | Nested SQLite savepoints | Real SQL execution: updates, reads, release, rollback, commit |
| | relational_joins.py | Number of joined relations | Real SQLite joins along a chain of permutations (max 64) |
| | concurrent_transactions.py | Number of overlapping clients | Simulated optimistic transactions; commit/abort and version conflicts |
| B_causal_worlds | dag_interventions.py | Causal path length in a layered DAG | Linear structural equations, factual observations, do-interventions |
| | confounded_interventions.py | Number of mediators | Matched observational/interventional units with a shared confounder |
| | noisy_counterfactuals.py | Number of nonlinear transitions | Abduct exogenous noise; intervene while holding noise fixed |
| C_revision_histories | git_diff_history.py | Number of consecutive patches | Synthetic edits or actual local Git diffs |
| | wiki_revision_history.py | Number of consecutive revisions | Synthetic document edits/reverts or local MediaWiki history |
| | compiler_repairs.py | Number of injected syntax bugs | Actual Python compiler diagnostics and successive fixes |
| | solver_backtracking.py | Number of binary variables | Actual recursive constraint search and backtracking (max 500) |
| D_execution_traces | stack_machine.py | Number of instruction blocks | Simulated stack machine, memory, bounded arithmetic |
| | recursive_calls.py | Nested calls below root | Call/return trace with actual recursive evaluation (max 500) |
| | sorting_traces.py | Number of input elements | Actual insertion-sort intermediate states |
| | python_execution.py | Number of loop iterations | Actual Python call, line and return events of a fixed generated program |

## Published baselines

See [baseline/README.md](baseline/README.md) for standalone implementations of
Hu et al.'s k-Shuffle Dyck (ACL 2025) and Lee et al.'s neural cellular automata
(2026), including paper settings, native token IDs and differences from upstream.
The NCA generator uses NumPy; the other generators remain standard-library only.

## Real revision histories (optional)

Synthetic patch/revision histories are generated without external data. To use real
histories, supply your own local source:

```bash
python C_revision_histories/git_diff_history.py --repo /path/to/git/repo \
  --max-depth 5 --num-samples 100 --output git.jsonl

python C_revision_histories/wiki_revision_history.py --xml /path/to/history.xml.bz2 \
  --max-depth 5 --num-samples 100 --output wiki.jsonl
```

Git mode requires the Git CLI and uses consecutive first-parent commits (the base
is identified by SHA, not a full repository snapshot). It reads up to
`--history-limit` commits. MediaWiki mode expects a full-history export with text,
not a current-only dump or revision metadata. It accepts XML or XML.bz2 and loads
up to `--max-pages` qualifying contiguous runs. These are local input modes: the
scripts do not download data. Inspect the input/output for secrets, personal data and
licenses before training or sharing; in particular, public access is not a blanket
license to redistribute revision content.

The examples are designed to study transferable operations, not to assert that
pre-pretraining on these sources improves downstream performance. Compare against
equal-compute natural-language baselines and shuffled/symbol-remapped controls.
