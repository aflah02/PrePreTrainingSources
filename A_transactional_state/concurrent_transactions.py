"""Simulate overlapping transactions with optimistic validation. Depth = concurrent clients."""

import argparse
import json
import random
import sys
def generate(rng, depth, args):
    balances = [rng.randint(20, 100) for _ in range(args.width)]
    versions = [0] * args.width
    lines = [f"INIT balances={balances} versions={versions}"]
    pending = {}
    # All transactions begin before any commits. Each stages a transfer privately.
    for client in range(depth):
        a, b = rng.sample(range(args.width), 2)
        amount = rng.randint(1, 10)
        pending[client] = (a, b, amount, versions[a], versions[b])
        lines += [
            f"T{client} BEGIN",
            f"T{client} READ A{a} => {balances[a]} version={versions[a]}",
            f"T{client} READ A{b} => {balances[b]} version={versions[b]}",
            f"T{client} WRITE A{a}={balances[a] - amount} A{b}={balances[b] + amount}",
        ]

    order = list(pending)
    rng.shuffle(order)
    for client in order:
        a, b, amount, va, vb = pending[client]
        lines.append(f"T{client} TRY_COMMIT")
        if versions[a] != va or versions[b] != vb:
            lines.append(f"T{client} ABORT (version conflict)")
        else:
            balances[a] -= amount
            balances[b] += amount
            versions[a] += 1
            versions[b] += 1
            lines.append(f"T{client} COMMIT")
        lines.append(f"STATE balances={balances} versions={versions}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-samples', type=int, default=100)
    parser.add_argument('--min-depth', type=int, default=1)
    parser.add_argument('--max-depth', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', default='-', help='JSONL path, or - for stdout')
    parser.add_argument('--width', type=int, default=4, help='number of accounts')
    args = parser.parse_args()
    if args.num_samples < 1 or not 1 <= args.min_depth <= args.max_depth:
        parser.error('require num-samples >= 1 and 1 <= min-depth <= max-depth')
    if args.width < 2:
        parser.error('width must be at least 2')
    rng = random.Random(args.seed)
    out = sys.stdout if args.output == '-' else open(args.output, 'w', encoding='utf-8')
    try:
        for _ in range(args.num_samples):
            depth = rng.randint(args.min_depth, args.max_depth)
            text = generate(rng, depth, args)
            record = {'source': 'concurrent_transactions', 'depth': depth, 'text': text}
            print(json.dumps(record, ensure_ascii=False), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == '__main__':
    main()
