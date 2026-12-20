"""Generate layered structural causal models and interventions. Depth = longest causal path length."""

import argparse
import json
import random
import sys
def generate(rng, depth, args):
    width = args.width
    roots = [f"X0_{i}" for i in range(width)]
    values = {name: rng.randint(-5, 5) for name in roots}
    equations = {}
    for layer in range(1, depth + 1):
        previous = [f"X{layer - 1}_{i}" for i in range(width)]
        for i in range(width):
            # Always connect to the previous layer; add a second parent if possible.
            parents = [previous[i]]
            if width > 1 and rng.random() < 0.7:
                parents.append(rng.choice([p for p in previous if p != previous[i]]))
            terms = [(rng.choice([-2, -1, 1, 2]), p) for p in parents]
            equations[f"X{layer}_{i}"] = (terms, rng.randint(-4, 4))
    lines = [f"ROOTS {json.dumps(values)}"]
    for node, (terms, bias) in equations.items():
        lines.append(f"{node} = " + " + ".join(f"({w} * {p})" for w, p in terms) + f" + ({bias})")

    def forward(interventions):
        state = values.copy()
        state.update(interventions)
        for node, (terms, bias) in equations.items():
            if node not in interventions:
                state[node] = sum(w * state[p] for w, p in terms) + bias
        return state

    factual = forward({})
    lines.append("OBSERVE " + json.dumps(factual))
    candidates = roots + [v for v in equations if not v.startswith(f"X{depth}_")]
    target = rng.choice(candidates)
    imposed = factual[target] + rng.choice([-3, -1, 1, 3])
    lines.append(f"DO({target}={imposed})")
    lines.append("OBSERVE " + json.dumps(forward({target: imposed})))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-samples', type=int, default=100)
    parser.add_argument('--min-depth', type=int, default=1)
    parser.add_argument('--max-depth', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', default='-', help='JSONL path, or - for stdout')
    parser.add_argument('--width', type=int, default=3, help='variables per causal layer')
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
            record = {'source': 'dag_interventions', 'depth': depth, 'text': text}
            print(json.dumps(record, ensure_ascii=False), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == '__main__':
    main()
