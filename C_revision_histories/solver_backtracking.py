"""Generate real backtracking traces for binary XOR constraint chains. Depth = number of variables."""

import argparse
import json
import random
import sys
def generate(rng, depth, args):
    # One XOR constraint per adjacent pair, plus an endpoint constraint.
    edges = [rng.randrange(2) for _ in range(depth-1)]
    first = rng.randrange(2)
    wrong_end = first
    for edge in edges:
        wrong_end ^= edge
    endpoint = wrong_end ^ 1  # force one unsuccessful root branch before success
    lines = [f"X{i-1} XOR X{i} = {e}" for i, e in enumerate(edges, 1)]
    lines.append(f"X{depth-1} = {endpoint}")
    assignment = []

    def search(i):
        if i == depth:
            return True
        order = [first, 1-first] if i == 0 else [0, 1]
        for value in order:
            lines.append(f"TRY X{i}={value}")
            if i and assignment[-1] ^ value != edges[i-1]:
                lines.append("REJECT XOR")
                continue
            if i == depth-1 and value != endpoint:
                lines.append("REJECT ENDPOINT")
                continue
            assignment.append(value)
            if search(i+1):
                return True
            assignment.pop()
            lines.append(f"BACKTRACK X{i}")
        return False

    found = search(0)
    assert found
    assert assignment[-1] == endpoint
    lines.append(f"SOLUTION {assignment}")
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
    if args.max_depth > 500:
        parser.error('max-depth must be <= 500 for recursive search')
    rng = random.Random(args.seed)
    out = sys.stdout if args.output == '-' else open(args.output, 'w', encoding='utf-8')
    try:
        for _ in range(args.num_samples):
            depth = rng.randint(args.min_depth, args.max_depth)
            text = generate(rng, depth, args)
            record = {'source': 'solver_backtracking', 'depth': depth, 'text': text}
            print(json.dumps(record, ensure_ascii=False), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == '__main__':
    main()
