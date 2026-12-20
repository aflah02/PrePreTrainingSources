"""Generate actual CPython line/call/return traces of small generated programs. Depth = loop iterations."""

import argparse
import json
import random
import sys
def generate(rng, depth, args):
    start = rng.randint(-20, 20)
    multiplier = rng.randint(2, 9)
    offset = rng.randint(1, 10)
    # Only execute this fixed template with generator-created integer literals.
    source = (
        "def update(value, i):\n"
        f"    if (value + i) % 2 == 0:\n"
        f"        return (value * {multiplier} + i) % 97\n"
        f"    return (value - {offset} + i) % 97\n"
        f"result = {start}\n"
        f"for i in range({depth}):\n"
        "    result = update(result, i)\n"
    )
    lines = ["PROGRAM\n" + source, "TRACE"]
    filename = "<generated>"
    compiled = compile(source, filename, "exec")

    def trace(frame, event, arg):
        if frame.f_code.co_filename != filename:
            return None
        if event in ("call", "line", "return"):
            # Filter out builtins/functions, keeping only the scalar local state.
            state = {k: v for k, v in frame.f_locals.items() if isinstance(v, int)}
            message = f"{event.upper()} {frame.f_code.co_name}:{frame.f_lineno} {json.dumps(state, sort_keys=True)}"
            if event == "return":
                message += f" => {arg}"
            lines.append(message)
        return trace

    namespace = {"__builtins__": {"range": range}}
    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        exec(compiled, namespace)
    finally:
        sys.settrace(previous)
    lines.append(f"RESULT {namespace['result']}")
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
            record = {'source': 'python_execution', 'depth': depth, 'text': text}
            print(json.dumps(record, ensure_ascii=False), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == '__main__':
    main()
