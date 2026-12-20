"""k-Shuffle Dyck baseline from Hu et al. (ACL 2025).

Independent implementation of the formal-language sampling procedure.
Paper: https://aclanthology.org/2025.acl-long.478/
Reference configuration: https://github.com/michahu/pre-pretraining
"""

import argparse
import json
import random
import sys


def generate(rng, k, length, cap, initial_depth=1, p_open=0.51):
    """Sample a prefix of k interleaved Dyck-1 languages.

    IDs 0..k-1 open a bracket type; IDs k..2k-1 close it.
    Each type balances independently (crossing pairs are allowed).
    """
    counts = [0] * k
    tokens = []
    peak = 0
    outstanding = 0
    for _ in range(length):
        opening = outstanding < initial_depth and len(tokens) < initial_depth
        if not opening:
            opening = outstanding == 0 or (
                outstanding < cap and rng.random() < p_open
            )
        if opening:
            kind = rng.randrange(k)
            counts[kind] += 1
            outstanding += 1
            peak = max(peak, outstanding)
            tokens.append(kind)
        else:
            kind = rng.choice([i for i in range(k) if counts[i]])
            counts[kind] -= 1
            outstanding -= 1
            tokens.append(kind + k)
    # The reference generator truncates at the sequence length, so the final
    # prefix may have unmatched open brackets. Never append forced closings.
    return tokens, peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--k", type=int, default=64, help="bracket types")
    parser.add_argument("--seq-length", type=int, default=2048)
    parser.add_argument("--initial-depth", type=int, default=1)
    parser.add_argument("--min-depth", type=int, default=8, help="minimum sampled depth cap")
    parser.add_argument("--max-depth", type=int, default=8, help="maximum sampled depth cap")
    parser.add_argument("--p-open", type=float, default=0.51)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="-", help="JSONL path, or - for stdout")
    args = parser.parse_args()
    if args.num_samples < 1 or args.k < 1:
        parser.error("num-samples and k must be positive")
    if not 1 <= args.initial_depth <= args.min_depth <= args.max_depth <= args.seq_length:
        parser.error("require 1 <= initial-depth <= min-depth <= max-depth <= seq-length")
    if not 0 <= args.p_open <= 1:
        parser.error("p-open must be in [0, 1]")

    rng = random.Random(args.seed)
    out = sys.stdout if args.output == "-" else open(args.output, "w", encoding="utf-8")
    try:
        for _ in range(args.num_samples):
            cap = rng.randint(args.min_depth, args.max_depth)
            tokens, peak = generate(rng, args.k, args.seq_length, cap,
                                    args.initial_depth, args.p_open)
            record = {
                "source": "k_shuffle_dyck",
                "depth": cap,
                "peak_depth": peak,
                "k": args.k,
                "tokens": tokens,
                "text": " ".join(map(str, tokens)),
            }
            print(json.dumps(record), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == "__main__":
    main()
