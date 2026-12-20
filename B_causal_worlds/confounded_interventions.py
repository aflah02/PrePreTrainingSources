"""Generate observational and interventional examples with confounding. Depth = mediator chain length."""

import argparse
import json
import random
import sys
def generate(rng, depth, args):
    # U causes both treatment X and outcome Y; X also affects Y through mediators.
    coefficients = [rng.choice([-2, -1, 1, 2]) for _ in range(depth)]
    confounder = rng.choice([-3, -2, 2, 3])
    lines = ["X = U + E"]
    previous = "X"
    for i, weight in enumerate(coefficients, 1):
        lines.append(f"M{i} = ({weight}) * {previous}")
        previous = f"M{i}"
    lines.append(f"Y = {previous} + ({confounder}) * U")

    def observe(u, e, do_x=None):
        x = u + e if do_x is None else do_x
        mediators = []
        last = x
        for weight in coefficients:
            last *= weight
            mediators.append(last)
        return [x, *mediators, last + confounder * u]

    lines.append("COLUMNS X " + " ".join(f"M{i}" for i in range(1, depth + 1)) + " Y")
    for unit in range(args.width):
        u, e = rng.randint(-5, 5), rng.randint(-2, 2)
        observed = observe(u, e)
        forced = observed[0] + rng.choice([-2, -1, 1, 2])
        intervened = observe(u, e, forced)
        lines.append(f"UNIT {unit} OBSERVE {observed}")
        lines.append(f"UNIT {unit} DO(X={forced}) {intervened}")
        lines.append(f"UNIT {unit} EFFECT Y={intervened[-1] - observed[-1]}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-samples', type=int, default=100)
    parser.add_argument('--min-depth', type=int, default=1)
    parser.add_argument('--max-depth', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', default='-', help='JSONL path, or - for stdout')
    parser.add_argument('--width', type=int, default=4, help='paired units per world')
    args = parser.parse_args()
    if args.num_samples < 1 or not 1 <= args.min_depth <= args.max_depth:
        parser.error('require num-samples >= 1 and 1 <= min-depth <= max-depth')
    if args.width < 1:
        parser.error('width must be positive')
    rng = random.Random(args.seed)
    out = sys.stdout if args.output == '-' else open(args.output, 'w', encoding='utf-8')
    try:
        for _ in range(args.num_samples):
            depth = rng.randint(args.min_depth, args.max_depth)
            text = generate(rng, depth, args)
            record = {'source': 'confounded_interventions', 'depth': depth, 'text': text}
            print(json.dumps(record, ensure_ascii=False), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == '__main__':
    main()
