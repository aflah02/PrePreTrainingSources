"""Generate insertion-sort execution traces. Depth = number of input elements."""

import argparse
import json
import random
import sys
def generate(rng, depth, args):
    values = [rng.randint(-99, 99) for _ in range(depth)]
    original = values.copy()
    lines = [f"INPUT {values}"]
    for i in range(1, len(values)):
        key = values[i]
        j = i-1
        lines.append(f"KEY index={i} value={key}")
        while j >= 0:
            greater = values[j] > key
            lines.append(f"COMPARE a[{j}]={values[j]} > {key} => {greater}")
            if not greater:
                break
            values[j+1] = values[j]
            lines.append(f"SHIFT a[{j+1}]=a[{j}] => {values}")
            j -= 1
        values[j+1] = key
        lines.append(f"INSERT a[{j+1}]={key} => {values}")
    assert values == sorted(original)
    lines.append(f"OUTPUT {values}")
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
            record = {'source': 'sorting_traces', 'depth': depth, 'text': text}
            print(json.dumps(record, ensure_ascii=False), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == '__main__':
    main()
