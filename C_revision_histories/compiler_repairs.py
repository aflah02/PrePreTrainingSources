"""Generate broken Python programs and real compile-error/repair traces. Depth = number of injected syntax bugs."""

import argparse
import json
import random
import sys
import difflib


def generate(rng, depth, args):
    broken, fixed = [], []
    for i in range(depth):
        value = rng.randint(1, 100)
        bad, good = rng.choice([
            (f"v{i} =\n", f"v{i} = {value}\n"),
            (f"v{i} = ({value} + )\n", f"v{i} = ({value} + 1)\n"),
            (f"if {value} > 0\n    v{i} = {value}\n", f"if {value} > 0:\n    v{i} = {value}\n"),
        ])
        broken.append(bad)
        fixed.append(good)
    current = broken.copy()
    lines = ["INITIAL\n" + "".join(current)]
    for i in range(depth):
        before = "".join(current)
        try:
            compile(before, "<generated>", "exec")
        except SyntaxError as error:
            lines.append(f"COMPILE ERROR line {error.lineno}: {error.msg}")
        else:
            raise AssertionError("an injected syntax bug unexpectedly compiled")
        current[i] = fixed[i]
        after = "".join(current)
        diff = difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                    fromfile="before.py", tofile="after.py")
        lines.append("REPAIR\n" + "".join(diff))
    final = "".join(current)
    compile(final, "<generated>", "exec")
    lines += ["COMPILE OK", "FINAL\n" + final]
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
            record = {'source': 'compiler_repairs', 'depth': depth, 'text': text}
            print(json.dumps(record, ensure_ascii=False), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == '__main__':
    main()
