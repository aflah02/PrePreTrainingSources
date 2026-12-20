"""Generate factual and counterfactual traces sharing exogenous noise. Depth = nonlinear chain length."""

import argparse
import json
import random
import sys
def generate(rng, depth, args):
    # Modular nonlinear functions keep values bounded even for long chains.
    modulus = 97
    root = rng.randrange(modulus)
    weights = [rng.randint(1, 5) for _ in range(depth)]
    noise = [rng.randrange(modulus) for _ in range(depth)]
    lines = [f"X0 = {root}"]
    for i, w in enumerate(weights, 1):
        lines.append(f"X{i} = (X{i-1} ** 2 + {w} * X{i-1} + U{i}) % {modulus}")

    def forward(x):
        values = [x]
        for w, u in zip(weights, noise):
            x = (x * x + w * x + u) % modulus
            values.append(x)
        return values

    factual = forward(root)
    lines.append(f"FACTUAL {factual}")
    # Each noise value is identified by the observed adjacent pair.
    inferred = [(factual[i+1] - factual[i]**2 - w*factual[i]) % modulus
                for i, w in enumerate(weights)]
    assert inferred == noise
    lines.append(f"INFER U1..U{depth} = {inferred}")
    alternate = (root + rng.randint(1, modulus-1)) % modulus
    lines.append(f"COUNTERFACTUAL DO(X0={alternate}), KEEP U FIXED")
    lines.append(f"RESULT {forward(alternate)}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-samples', type=int, default=100)
    parser.add_argument('--min-depth', type=int, default=1)
    parser.add_argument('--max-depth', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', default='-', help='JSONL path, or - for stdout')
    args = parser.parse_args()
    if args.num_samples < 1 or not 1 <= args.min_depth <= args.max_depth:
        parser.error('require num-samples >= 1 and 1 <= min-depth <= max-depth')
    rng = random.Random(args.seed)
    out = sys.stdout if args.output == '-' else open(args.output, 'w', encoding='utf-8')
    try:
        for _ in range(args.num_samples):
            depth = rng.randint(args.min_depth, args.max_depth)
            text = generate(rng, depth, args)
            record = {'source': 'noisy_counterfactuals', 'depth': depth, 'text': text}
            print(json.dumps(record, ensure_ascii=False), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == '__main__':
    main()
