"""Generate instruction-level stack/register execution traces. Depth = number of instruction blocks."""

import argparse
import json
import random
import sys
def generate(rng, depth, args):
    memory = [rng.randint(-10, 10) for _ in range(args.width)]
    stack = []
    modulus = 997
    lines = [f"INIT M={memory} STACK=[] MODULUS={modulus}"]

    def execute(op, operand=None):
        if op == "LOAD":
            stack.append(memory[operand])
        elif op == "PUSH":
            stack.append(operand)
        elif op in ("ADD", "SUB", "MUL"):
            b, a = stack.pop(), stack.pop()
            stack.append({"ADD": a+b, "SUB": a-b, "MUL": a*b}[op] % modulus)
        elif op == "STORE":
            memory[operand] = stack.pop()
        else:
            raise ValueError(op)
        instruction = op if operand is None else f"{op} {operand}"
        lines.append(f"{instruction} => STACK={stack} M={memory}")

    for _ in range(depth):
        execute("LOAD", rng.randrange(args.width))
        if rng.random() < 0.5:
            execute("LOAD", rng.randrange(args.width))
        else:
            execute("PUSH", rng.randint(-5, 5))
        execute(rng.choice(["ADD", "SUB", "MUL"]))
        execute("STORE", rng.randrange(args.width))
        assert not stack
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-samples', type=int, default=100)
    parser.add_argument('--min-depth', type=int, default=1)
    parser.add_argument('--max-depth', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', default='-', help='JSONL path, or - for stdout')
    parser.add_argument('--width', type=int, default=4, help='number of memory slots')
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
            record = {'source': 'stack_machine', 'depth': depth, 'text': text}
            print(json.dumps(record, ensure_ascii=False), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == '__main__':
    main()
