# Published pre-pretraining baselines

Two recent PPT methods with publicly released reference implementations. These
are standalone generator ports, not training pipelines. Use identical token and
compute budgets when comparing to the A–D generators.

Both scripts emit one JSONL object per sample, with the same `source`, `depth`
and `text` fields as A–D, plus a `tokens` array of native integer token IDs for
reproducing the papers' synthetic vocabularies. **The whitespace-separated
decimal text is not equivalent to the native IDs after an ordinary tokenizer.**
Use `tokens` for direct-ID training with a suitable vocabulary, or `text` for a
consistently retokenized experiment. Do not mix the two budget definitions.

## 1. k-Shuffle Dyck — Hu et al., ACL 2025

**Between Circuits and Chomsky: Pre-pretraining on Formal Languages Imparts
Linguistic Biases**  
[Paper](https://aclanthology.org/2025.acl-long.478/) ·
[Reference generator](https://github.com/michahu/pre-pretraining/blob/main/src/grammar.py) ·
[Released data config](https://github.com/michahu/pre-pretraining/blob/main/scripts/make_ppt_data.sh)

The generator tracks outstanding openings independently for each bracket type,
allowing crossed dependencies. Every closing token must refer to an outstanding
opening of its type. Valid prefixes can end with unmatched openings.

```bash
python baseline/k_shuffle_dyck/generate.py \
  --num-samples 100000 --k 64 --seq-length 2048 \
  --initial-depth 1 --min-depth 8 --max-depth 8 --p-open 0.51 \
  --seed 42 --output shuffle_dyck.jsonl
```

Defaults match the released data-generation configuration: 64 types, 128 token
IDs, 2048 tokens per document, opening probability 0.51, initial depth 1 and
depth cap 8. The paper describes an opening probability of 0.5; use
`--p-open 0.5` for that setting. The two depth flags sample a per-document
**maximum number of outstanding brackets**; the actual highest number reached
is separately reported as `peak_depth`. Try `--k 128` for the larger vocabulary
examined in the paper. Seeded output reproduces the distribution, not the
authors' literal RNG stream. Pure Python; no dependencies.

## 2. Neural cellular automata (NCA) — Lee et al., 2026

**Training Language Models via Neural Cellular Automata**  
[Paper](https://arxiv.org/abs/2603.10055) ·
[Reference code](https://github.com/danihyunlee/nca-pre-pretraining) ·
[Released config](https://github.com/danihyunlee/nca-pre-pretraining/blob/main/scripts/prepretraining/nca_prepretraining.sh)

The rule is a randomly initialized, frozen neural transition network on a
periodic grid. Rules are screened by gzip compression ratio (over packed int32
patch IDs), then a fresh trajectory is rolled out with the accepted rule.
Each 2×2 patch is a base-10 integer token; the original default vocabulary
uses IDs 0–9999 for patches and 10000/10001 for grid boundaries.

```bash
pip install numpy
python baseline/neural_cellular_automata/generate.py \
  --num-samples 10000 --seq-length 1024 --seed 42 --output nca.jsonl
```

The default `--preset release` follows the released script: 12×12 grid, 10
colors, 2×2 patches, temperature 0.0001, 10 burn-in steps, frame stride 1,
a 10-frame screening rollout and gzip acceptance band (0.5, 1.0).
The release uses random initial categorical logits and wrap-pads all input
axes (including channels). `--preset paper` instead uses the paper's stated
uniform initial grid, spatial-only wrapping, temperature 0.001 and no burn-in;
both presets use the released 10-frame patch-ID screening protocol.
Temperature and burn-in are independently overridable.

The `--min-gzip` and `--max-gzip` flags control screened rule complexity,
not a guaranteed compression ratio of the independent exported trajectory.
For example, try `--min-gzip 0.3 --max-gzip 0.4` for the narrower band used
in the released instructions for code experiments.

By default the generator truncates a trajectory to 1024 native tokens, so
the last frame can be partial. For complete variable-depth trajectories instead,
use `--min-depth 4 --max-depth 16` without `--seq-length`. Here depth is the
number of grid frames (including any final partial frame in sequence-length
mode).

This is a NumPy port of the published model and serialization, not a byte-for-byte
JAX/Flax reproduction; rules, random numbers and floating-point results can
differ. The original implementation is optimized for accelerators and may be
preferable for very large-scale experiments. NumPy 1.20+ required; no JAX,
Flax, PyTorch or network access required for generation. The original MIT
license is included in the directory.
