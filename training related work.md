# Training related work: pre-pretraining

Initial scope: the two generators in [baseline/](baseline/README.md), **k-Shuffle Dyck**
and **neural cellular automata (NCA)**. This is a training-recipe comparison,
not a claim that PPT always improves performance.

## 1. At a glance

PPT = pre-pretraining on synthetic data; PT = subsequent language/code/math
pretraining. M and B mean decimal millions and billions. PPT share below is
PPT tokens / (PPT + PT tokens), not a fraction of GPU time. Token counts are
rounded where reported as approximate by the authors.

| Work / main experiment | Model | Synthetic PPT | Main PT | PPT token share | Reported hardware |
|---|---|---:|---:|---:|---|
| Hu et al. (2025), C4 | Pythia 160M | ~32.8M (500 updates) | ~0.665B (10k updates) | ~4.7–4.8% | A100 or H100, 80GB |
| Hu et al. (2025), C4 | Pythia 1B | ~32.8M (500 updates) | ~1.63B (25k updates) | ~2.0% | A100 or H100, 80GB |
| Lee et al. (2026 v2), OpenWebMath | Llama-based 1.6B | 164M | 4B | 3.94% | H200 |
| Lee et al. (2026 v2), OpenWebText | Llama-based 1.6B | 164M | 9B | 1.79% | H200 |
| Lee et al. (2026 v2), CodeParrot | Llama-based 1.6B | 164M | 13B | 1.25% | H200 |
| Lee et al. (2026 v2), FineWeb-Edu | Llama-based 1.6B | 164M | 32B | 0.51% | H200 |
| Lee et al. (2026 v2), FineWeb-Edu | Llama-based 3B | 164M (standard PPT budget) | 98B | 0.17% | H200 |

Sources: Hu et al., §§3–4, 6, Appendix B [1]; Lee et al. v2, §§4–5,
Appendix C [2]. The paper-specific details below distinguish reported values,
calculations from those values, and released script defaults.

## 2. k-Shuffle Dyck — Hu et al., ACL 2025

**Between Circuits and Chomsky: Pre-pretraining on Formal Languages Imparts
Linguistic Biases** — Michael Y. Hu, Jackson Petty, Chuan Shi, William Merrill
and Tal Linzen. [Paper][hu] · [Reference implementation][hu-code]

### Model architecture

The study trains randomly initialized Pythia (GPT-NeoX) architectures, rather
than starting from Pythia's already-trained language checkpoints. The majority
of experiments are at 160M; the larger experiment is 1B. Architecture dimensions
are from the Pythia model documentation [3]; the training settings below are
Hu's settings, not the original Pythia training recipe.

| Model | Nominal total params | Transformer layers | Hidden size | Attention heads |
|---|---:|---:|---:|---:|
| Pythia-160M | 160M | 12 | 768 | 12 |
| Pythia-1B | 1B | 16 | 2,048 | 8 |

### Token budget and training stages

The paper uses synthetic formal-language PPT followed by C4 pretraining. It
keeps the normal PT horizon fixed when comparing final performance, so a full
PPT experiment initially has **additional** synthetic tokens versus a scratch
run. It separately estimates how much earlier the PPT model can reach the
scratch model's final loss.

| Experiment | PPT updates | PPT tokens (calculated) | PT updates | PT tokens (paper) | Total updates |
|---|---:|---:|---:|---:|---:|
| 160M, selected Shuffle Dyck | 500 | 32,768,000 | 10,000 | ~665M | 10,500 |
| 1B, selected Shuffle Dyck | 500 | 32,768,000 | 25,000 | ~1.63B | 25,500 |

The effective batch is 32 sequences × 2,048 tokens = 65,536 tokens per
update. Consequently, the nominal fully packed PT budgets calculated from the
step counts are 655.36M and 1.6384B; these differ slightly from the paper's
rounded 665M and 1.63B figures. The PPT shares derived from steps are 4.76%
and 1.96%, respectively. Using the paper's rounded PT counts gives similar
percentages.

At 160M, the authors sweep PPT from 500 to 4,000 updates (approximately
33M–262M tokens). The best tested k-Shuffle Dyck duration is 500 updates;
ordinary k-Dyck favors 1,000. More PPT is not invariably better. Main
Shuffle Dyck settings: k=64 types (128 symbols), 2,048-symbol documents, and
a nominal opening probability of 0.5. The released generator caps outstanding
brackets at 8 and defaults to 0.51; the paper also tests k=32, 128 and 256
(k=128 gives the best performance in its vocabulary sweep).

Sources: [1], §4, Figure 3, §6, Figure 6, Appendix B; [released generator
and launch configuration][hu-gen].

### Optimization and LR schedule (paper Appendix B, Table 2)

The same hyperparameters apply to both phases.

| Hyperparameter | PPT and PT |
|---|---|
| Microbatch size | 16 sequences |
| Gradient accumulation | 2 |
| Effective batch size | 32 sequences |
| Context length | 2,048 |
| Optimizer | AdamW |
| Adam betas | (0.9, 0.999) |
| Adam epsilon | 1e-6 |
| Nominal peak learning rate | 5e-4 |
| LR floor | 5e-5 |
| Schedule | Cosine decay with warmup |
| Warmup | 1,000 updates, in each phase |
| Weight decay | 0.1 |
| Gradient-norm clipping | 1.0 |
| Precision | bf16 |

**Important schedule detail:** the 500-step PPT phase still has a configured
1,000-step warmup. It ends *during* warmup, rather than after a complete cosine
schedule. Under a linear warmup from zero, its terminal LR would be about
2.5e-4; this is a derived illustration, not a separately reported measurement.
PT begins a new LR warmup and uses the transferred model parameters. The paper
specifies direct parameter transfer; released scripts instantiate a new trainer
from the PPT checkpoint for PT, not a continuous optimizer resume.
The paper's C4-PPT control therefore also warms up twice.

**Tokenization/transfer:** the released preprocessing tokenizes the
space-separated decimal symbol text with the Pythia tokenizer, truncating to
2,048 tokens. For close reproduction use our generator's `text` field and
this tokenizer; feeding its native integer IDs directly is a different
symbol-to-embedding mapping. The paper does not specify resetting embedding
or output weights at transfer (unlike NCA); its code loads the full checkpoint.

### Hardware and practical reproduction

- Paper Appendix B specifies **NVIDIA A100 or H100 GPUs, 80GB**. It does not
  provide the GPU count per reported run, measured runtimes or aggregate GPU-hours.
- The released 160M Slurm scripts request **1 GPU** on 1 node, with a 24-hour
  PPT job limit and 48-hour PT job limits. These are allocation limits, not
  observed runtimes or proof of the hardware count for the paper's 1B run.
- The authors provide a [W&B project][hu-wandb], a
  [500-step PPT checkpoint][hu-ppt-ckpt] and a
  [PPT + C4 checkpoint][hu-pt-ckpt].
- The October 2025 repository README explicitly describes its released runs
  as illustrative rather than an exact reproduction of the published results.
  In particular, the released `train.py` defaults are batch size 32 per
  device, accumulation 1, LR 1e-3, 500 warmup steps and a minimum LR ratio
  of 0.1, rather than the paper's Table 2 settings. Override them to
  match the paper rather than silently mixing configurations.

Sources: [1], Appendix B; [reference trainer][hu-train],
[Slurm PPT][hu-slurm-ppt], [Slurm PT][hu-slurm-pt],
[preprocessing][hu-tokenize], [repository README][hu-code].

### Reported results and controls

The 1B run reaches the scratch model's final C4 loss after approximately
1.10B **total** tokens (including PPT), versus 1.63B for scratch: about
33% fewer tokens. This is a loss-matched efficiency comparison, not the
full endpoint or measured GPU-time reduction. At 160M the reported
marginal rate of substitution for Shuffle Dyck is 7.15 (Table 5).
The experiments compare against scratch, natural-language PPT, random
binary/integer sequences and alternative formal grammars; they evaluate
C4 loss, BLiMP and verbatim retrieval. The scale study does not establish
the same savings at substantially longer PT budgets.

## 3. Neural cellular automata — Lee et al., 2026

**Training Language Models via Neural Cellular Automata** — Dan Lee,
Seungwook Han, Akarsh Kumar and Pulkit Agrawal.
[Paper v2 (11 Nov 2026)][nca-v2] · [Original v1 (9 Mar 2026)][nca-v1] ·
[Reference implementation][nca-code]

The revised v2 is the main reference here: it adds 3B model runs, longer
FineWeb-Edu training and compute reporting. Earlier v1 settings are noted
where they differ.

### Models and training data

Model-scale sweep: **400M, 600M, 1.6B, 3B** Llama-style decoders. Most main
domain/benchmark experiments use 1.6B. The smaller model architecture and
per-run hardware details are not fully enumerated in the paper.

| Model | Transformer layers | Hidden size | Attention heads | Main PT context |
|---|---:|---:|---:|---:|
| Llama-based 1.6B | 24 | 2,048 | 32 | 1,024 |
| Llama-based 3B | 26 | 3,072 | 32 | 2,048 |

The original v1 description explicitly uses weight tying for the 1.6B model.
V2 transfers all parameters except the input embedding and output layers
and updates the entire model during main PT.

The usual PPT data budget is **164M native NCA tokens**, with a fresh rule
per trajectory, a 12×12 grid, 10 states, a 2×2 patch vocabulary (10,000
patch tokens + grid boundary markers), and rule-complexity filtering above
0.5 gzip compression ratio (paper §4.2). No natural-language tokens are
mixed into this NCA PPT phase. Code-oriented complexity sweeps also
test more compressible rules, particularly 0.3–0.4.

### Token budgets, shares and estimated optimizer updates (v2)

The domain-specific PT runs are separate one-epoch runs, not one
combined corpus. The 1.6B model is evaluated across all four corpora;
the 3B model extends FineWeb-Edu to 98B and appears in the OpenWebText
scale comparison. The following update counts are calculated using the
published rounded token totals and Table 1 **global effective batches**,
assuming full-length sequences; they are not logged exact step counts.

| Model | PT corpus | PPT tokens | PT tokens | Combined tokens | PPT share | PT updates (~) |
|---|---|---:|---:|---:|---:|---:|
| 1.6B | OpenWebMath | 164M | 4B | 4.164B | 3.94% | 7,629 |
| 1.6B | OpenWebText | 164M | 9B | 9.164B | 1.79% | 17,166 |
| 1.6B | CodeParrot | 164M | 13B | 13.164B | 1.25% | 24,796 |
| 1.6B | FineWeb-Edu | 164M | 32B | 32.164B | 0.51% | 61,035 |
| 3B | OpenWebText | 164M | 9B | 9.164B | 1.79% | 2,146 |
| 3B | FineWeb-Edu | 164M | 98B | 98.164B | 0.17% | 23,365 |

PPT update arithmetic: 32 × 1,024 = 32,768 tokens/update at 1.6B,
so 164M ≈ 5,005 updates (about 5,000); 32 × 2,048 = 65,536
tokens/update at 3B, so 164M ≈ 2,502 updates (about 2,500). PT uses
512 × 1,024 = 524,288 tokens/update at 1.6B and 2,048 × 2,048 =
4,194,304 tokens/update at 3B.

Sources: [2], §§4.2–4.4, Figures 2–3, Appendix C Table 1. The 400M/600M
OpenWebText comparison is in Figure 3(b); the main Table 1 does not give
separate batch/step recipes for those sizes.

### Optimization and LR schedule (v2 Appendix C, Table 1)

| Hyperparameter | PPT (1.6B / 3B) | PT 1.6B | PT 3B |
|---|---|---|---|
| Effective batch (sequences) | 32 | 512 | 2,048 |
| Sequence length | 1,024 / 2,048 | 1,024 | 2,048 |
| Peak LR | 1e-4 | 5e-4 text/math/FineWeb-Edu; 2e-4 code | 1e-4 FineWeb-Edu; 3e-4 OpenWebText |
| LR schedule | Cosine with warmup | Cosine with warmup | Cosine with warmup |
| Warmup | 10% | 10% | 10% |
| Optimizer | AdamW | AdamW | AdamW |
| Weight decay | None | 1e-4 | 0.1 |
| Gradient clipping | None | 1.0 | 1.0 |

With the derived update counts, a 10% warmup for the reported 164M-token
PPT horizon would be around 500 (1.6B) / 250 (3B) updates. The paper
does not specify the cosine LR floor, optimizer betas, epsilon, exact
microbatch/accumulation splits or training precision in this table.
Those should not be inferred from hardware alone.

The authors search batch sizes of 32–512, learning rates from 1e-3 to
1e-5 and weight decays from 0.1 to 1e-6; settings are tuned for the
methods. They report four training seeds for the primary NCA, scratch
and C4-PPT pipelines and at least two for ablations.

**Version difference:** the March v1 paper reported a PPT effective
batch of 16, 1.6B as the largest model, and 4B/9B/13B single-epoch PT
runs; v2 states effective batch 32, adding the 3B and 32B/98B-token
experiments. Do not mix the v1 and v2 batch tables.

### Released launch settings and schedule discrepancy

The public 1.6B [NCA PPT script][nca-launch] uses microbatch 16,
gradient accumulation 2 (effective 32 in its training loop), length
1,024, bf16 autocast, LR 1e-4, temperature 1e-4, 10 burn-in steps,
16,000 training rules, `train_num_sim=500`, 100 epochs, 10 warmup
epochs and rule regeneration every epoch. The released code's
[training loop][nca-loop] computes each epoch's sample count as
`500 * 16 * 2 = 16,000` trajectories, i.e. 16.384M processed tokens
per epoch and 500 optimizer updates per epoch.

- A 10-epoch checkpoint therefore corresponds to **163.84M tokens and
  5,000 optimizer updates**; the [OpenWebText PT launch script][nca-owt]
  suggests a 10-epoch checkpoint.
- Running all 100 launch-script epochs would instead process ~1.6384B
  tokens (50k optimizer updates). The configured 10 warmup epochs equal
  5k updates. In this launch recipe, the 10-epoch checkpoint is taken at
  the end of warmup, unlike a 10%-warmup schedule over a 164M-token run.
  This is arithmetic from public code, not evidence that every v2
  experiment used that checkpoint/scheduler.
- V2 Table 1 says AdamW; the released PPT loop constructs
  `torch.optim.Adam` and uses no weight decay. The released
  [scheduler][nca-scheduler] warms up linearly then decays toward zero.
- The public launcher enables distributed execution, but does not state
  a GPU count. In the released trainer, visible GPUs may be used via
  DataParallel. The public PT launchers specify fp16 autocast and
  domain-specific LR; the CodeParrot script specifies microbatch 16,
  accumulation 32 and a warmup argument of 750. These are implementation
  details, not substitutes for the v2 paper table.
- The NCA training dataset masks the first grid's labels. Distinguish
  processed input tokens from supervised loss-bearing positions if
  reproducing the objective. Our baseline exports packed integer IDs;
  it does not implement the original masking, batch packing or trainer.

Sources: [NCA launch][nca-launch], [PPT training loop][nca-loop],
[PT launch: OpenWebText][nca-owt], [PT launch: CodeParrot][nca-code-launch],
[utility scheduler][nca-scheduler], [2]. Original v1 and v2 specifications
are not interchangeable.

### Hardware and compute

V2 Appendix C reports training on multiple **NVIDIA H200 nodes** and
more than **20,000 compute hours** for the paper's main results and
ablations combined. The authors do not state the count of nodes or
GPUs per run, per-model PPT/PT runtimes, or a phase-by-phase hardware
breakdown. The aggregate figure is not the cost of a single training
run. V1 lacks comparable hardware reporting. V2 also describes data
generation as inexpensive relative to LM training; that is the authors'
reported observation, not a benchmark of our NumPy generator.

### Main outcomes and fine-tuning

The v2 paper reports improvements of up to about 6% in final validation
perplexity and up to 1.6× token convergence speed; it also compares
164M NCA tokens against 1.6B natural-language PPT tokens. These are
token/perplexity comparisons, not measured 1.6× wall-clock speedups.
The comparison includes scratch, k-Dyck (k=128 with unbounded potential
depth; §4.3 labels it k-Dyck rather than explicitly identifying the
Shuffle variant, and the depth setting differs from our default capped
generator), C4-PPT and FineWeb-Edu-PPT.

For downstream evaluations the 1.6B models pretrained on OpenWebMath
and OpenWebText are fine-tuned on GSM8K and BigBench-Lite respectively;
v2 Appendix D states 10 epochs and LR 1e-5 for both, with GSM8K rationale
traces included. HumanEval is evaluated without task-specific tuning.
The gains on GSM8K and BigBench-Lite are modest but statistically
significant in the paper; HumanEval's pass@1 improvement is not
statistically significant. V1 describes a different BigBench-Lite
fine-tuning recipe (1 epoch, LR 5e-6).

## 4. Later evidence directly relevant to these two baselines

Two subsequent studies are useful for choosing a realistic compute budget.
They are not new generators in this repository.

- **Yamaguchi et al., September 2026**, [Synthetic Pre-pretraining Survives Scale,
  but Not as a Grammatical Prior][scale], §§3–6 and Appendix A.2:
  500M/1B/3B/7B models, 500 PPT updates with an effective batch of 512
  × 4,096 tokens (~1.05B PPT tokens); standard PT 10k updates (~21B),
  extended Shuffle-Dyck PT 100B (3B) or 75.5B (7B). NCA is also tested
  at 3B/21B; the long 7B run is Shuffle-Dyck, not NCA. The standard PPT
  token share is ~4.76%. Their 3B measurement on **16 A100 40GB GPUs**
  reports ~56.5 GPU-hours for PPT and ~1,136 GPU-hours for 21B PT
  (about 4.74% of combined wall time). The paper uses AdamW with
  linear warmup, a stable LR phase and cosine decay; it resets optimizer
  states between stages, and reports performance improvements associated
  with long-range retrieval rather than grammar. Its preprocessing uses
  a subword tokenizer even for the NCA patch text, so its token budget
  differs from the native-ID recipe in Lee et al.
- **Stern et al., October 2026**, [Rethinking Pre-pretraining][rethink],
  §§3–6: their additive setting uses 336M models and PT budgets
  of 50M, 100M or 1B tokens, sweeping PPT from 5M to 1B tokens.
  A larger fixed-budget experiment uses an 881M model, 50B total tokens
  and a nominal 1% synthetic-compute allocation (about 500M PPT tokens)
  for NCA and k-Dyck. In their matched-FLOP regimes, synthetic PPT
  does not reliably beat spending that compute on natural language;
  results are sensitive to initialization and whether PPT receives
  extra compute. Their notation k-Dyck actually denotes k-Shuffle Dyck
  (k=128, depth cap 16, opening probability 0.5; Appendix A.1).
  This makes fixed-total-compute controls essential.

## 5. Suggested initial experiment for this repository

**Proposal, not a published training result.** A sensible low-cost first
comparison is Pythia-160M (12 layers, 768 hidden) at the Hu 65,536-token
batch, 500 synthetic updates (~32.8M actual LM tokens), and 10k natural
language updates (~655M nominal tokens). The later large-scale NCA recipe
can be tested after screening data at this scale. For a common model and
tokenizer, use the same optimizer, schedule, checkpoint boundaries and
random initialization per paired seed across all sources.

| Experiment | PPT updates | Natural language PT updates | Total updates |
|---|---:|---:|---:|
| Scratch, fixed total | 0 | 10,000 | 10,000 |
| Synthetic PPT, fixed total | 500 | 9,500 | 10,000 |
| Natural-language PPT control, fixed total | 500 | 9,500 | 10,000 |
| Synthetic PPT, additive (Hu-like) | 500 | 10,000 | 10,500 |
| Scratch, longer compute control | 0 | 10,500 | 10,500 |

Use the same held-out natural-language validation set and compare final loss
and loss versus total tokens/FLOPs. Also compare continuous PT against
the natural-language two-stage control (which deliberately restarts warmup).
Add a shuffled synthetic-data control. Run at least three paired seeds if
resources permit; test a second initialization strategy if investigating
durability.

For a rough compute estimate, dense-transformer training is often approximated
as 6 × model parameters × processed training tokens FLOPs; it ignores
attention/context effects, embeddings and systems overhead. At nominal
160M parameters, ~688M combined tokens corresponds to ~6.6e17 FLOPs by
that approximation, but actual GPU time depends on achieved throughput.
Measure processed tokens/sec on the intended GPU and batch size during a
short pilot, then estimate wall hours = total tokens / (tokens/sec × 3600),
GPU-hours = wall hours × GPU count. Do not interpret that estimate as a
published runtime.

When mixing our baseline and A–D data for a matched-token experiment,
measure **post-tokenization LM tokens**. Hu's public pipeline tokenizes
decimal text, whereas Lee's pipeline trains on patch IDs and resets
embedding/output layers between stages. Native-ID versus shared-tokenizer
training changes the embedding transfer protocol and output-head compute.
Match or directly measure total FLOPs rather than assuming equal tokens
always imply equal compute.

## Sources

1. Hu et al. (2025), ACL, [paper][hu], especially §§3–4 and 6, Appendix B
   Table 2 and Appendix Table 5. DOI: 10.18653/v1/2025.acl-long.478.
2. Lee et al. (2026), arXiv:2603.10055 [v2][nca-v2], especially §§4–5,
   Appendix C Table 1 and Appendix D; [v1][nca-v1] for version differences.
3. EleutherAI, [Pythia model architecture table][pythia].
4. Yamaguchi et al. (2026), [arXiv:2609.39827][scale].
5. Stern et al. (2026), [arXiv:2610.40051][rethink].

Reference code inspected at Hu commit `5c937ca` and NCA commit
`bdd1c71`. Paper values above take precedence over demo/released scripts
when describing reported experiments. Calculated percentages and step counts
are labeled rather than presented as directly observed training metrics.

[1]: https://aclanthology.org/2025.acl-long.478.pdf
[2]: https://arxiv.org/html/2603.10055v2
[3]: https://huggingface.co/EleutherAI/pythia-1b
[hu]: https://aclanthology.org/2025.acl-long.478.pdf
[hu-code]: https://github.com/michahu/pre-pretraining/tree/5c937ca9bd8a61e89182019516697b3e173b125f
[hu-gen]: https://github.com/michahu/pre-pretraining/blob/5c937ca9bd8a61e89182019516697b3e173b125f/scripts/make_ppt_data.sh
[hu-train]: https://github.com/michahu/pre-pretraining/blob/5c937ca9bd8a61e89182019516697b3e173b125f/train.py
[hu-tokenize]: https://github.com/michahu/pre-pretraining/blob/5c937ca9bd8a61e89182019516697b3e173b125f/src/utils.py
[hu-slurm-ppt]: https://github.com/michahu/pre-pretraining/blob/5c937ca9bd8a61e89182019516697b3e173b125f/scripts/slurm_pretrain_shuff_dyck.sh
[hu-slurm-pt]: https://github.com/michahu/pre-pretraining/blob/5c937ca9bd8a61e89182019516697b3e173b125f/scripts/slurm_pretrain_c4_shuff_dyck.sh
[hu-wandb]: https://wandb.ai/myhu/pre-pretraining
[hu-ppt-ckpt]: https://huggingface.co/michahu8/pythia-160m-shuffle-dyck-500steps
[hu-pt-ckpt]: https://huggingface.co/michahu8/pythia-160m-sd-500-c4-10k
[pythia]: https://huggingface.co/EleutherAI/pythia-1b
[nca-v2]: https://arxiv.org/html/2603.10055v2
[nca-v1]: https://arxiv.org/html/2603.10055v1
[nca-code]: https://github.com/danihyunlee/nca-pre-pretraining/tree/bdd1c71e04eb2e5a2c91481faf278e95846b4431
[nca-launch]: https://github.com/danihyunlee/nca-pre-pretraining/blob/bdd1c71e04eb2e5a2c91481faf278e95846b4431/scripts/prepretraining/nca_prepretraining.sh
[nca-loop]: https://github.com/danihyunlee/nca-pre-pretraining/blob/bdd1c71e04eb2e5a2c91481faf278e95846b4431/src/nca_ppt.py
[nca-scheduler]: https://github.com/danihyunlee/nca-pre-pretraining/blob/bdd1c71e04eb2e5a2c91481faf278e95846b4431/utils/util.py
[nca-owt]: https://github.com/danihyunlee/nca-pre-pretraining/blob/bdd1c71e04eb2e5a2c91481faf278e95846b4431/scripts/pretraining/owt_ft.sh
[nca-code-launch]: https://github.com/danihyunlee/nca-pre-pretraining/blob/bdd1c71e04eb2e5a2c91481faf278e95846b4431/scripts/pretraining/ft_codeparrot.sh
[scale]: https://arxiv.org/html/2609.39827v1
[rethink]: https://arxiv.org/html/2610.40051v1
