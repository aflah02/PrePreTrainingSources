"""Generate nested function call/return traces. Depth = number of nested calls below the root."""

import argparse
import json
import random
import sys
def generate(rng, depth, args):
    operators = [rng.choice(["add", "multiply", "subtract"]) for _ in range(depth)]
    operands = [rng.randint(1, 5) for _ in range(depth)]
    leaf = rng.randint(-10, 10)
    modulus = 997  # bound integer sizes across deep calls
    lines = [f"LEAF={leaf} MODULUS={modulus}"]
    for i, (operator, operand) in enumerate(zip(operators, operands)):
        lines.append(f"f{i} = {operator}(f{i+1}(), {operand}) mod {modulus}")

    def call(i):
        lines.append(f"CALL f{i}()")
        if i == depth:
            result = leaf
        else:
            x = call(i+1)
            y = operands[i]
            if operators[i] == "add":
                result = (x+y) % modulus
            elif operators[i] == "multiply":
                result = (x*y) % modulus
            else:
                result = (x-y) % modulus
        lines.append(f"RETURN f{i} => {result}")
        return result

    call(0)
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
        parser.error('max-depth must be <= 500 for recursive calls')
    rng = random.Random(args.seed)
    out = sys.stdout if args.output == '-' else open(args.output, 'w', encoding='utf-8')
    try:
        for _ in range(args.num_samples):
            depth = rng.randint(args.min_depth, args.max_depth)
            text = generate(rng, depth, args)
            record = {'source': 'recursive_calls', 'depth': depth, 'text': text}
            print(json.dumps(record, ensure_ascii=False), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == '__main__':
    main()
