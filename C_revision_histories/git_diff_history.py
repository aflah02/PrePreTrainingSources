"""Generate patch sequences, or extract local Git history. Depth = number of consecutive commits."""

import argparse
import json
import random
import sys
import difflib
import subprocess


def patch(before, after):
    return "".join(difflib.unified_diff(before, after, fromfile="a/config.txt", tofile="b/config.txt"))


def git(repo, *commands):
    return subprocess.check_output(["git", "-C", repo, *commands], text=True, encoding="utf-8", errors="replace")


def generate(rng, depth, args):
    if args.repo:
        # rev-list is newest first; choose a contiguous first-parent history window.
        end = rng.randrange(depth, len(args.commits))
        commits = list(reversed(args.commits[end-depth:end+1]))
        lines = [f"BASE {commits[0]}"]
        for parent, child in zip(commits, commits[1:]):
            diff = git(args.repo, "diff", "--no-ext-diff", "--no-textconv", parent, child, "--")
            lines.append(f"COMMIT {child}\n{diff}")
        return "\n".join(lines)

    current = [f"key_{i} = {rng.randint(0, 100)}\n" for i in range(args.width)]
    lines = ["BASE\n" + "".join(current)]
    old_versions = [current.copy()]
    next_key = args.width
    for step in range(depth):
        before = current.copy()
        operation = rng.choice(["update", "insert", "delete", "revert"])
        if operation == "update" and current:
            i = rng.randrange(len(current))
            key = current[i].split(" = ")[0]
            current[i] = f"{key} = {rng.randint(101, 200)}\n"
        elif operation == "delete" and len(current) > 1:
            current.pop(rng.randrange(len(current)))
        elif operation == "revert" and len(old_versions) > 1:
            current = rng.choice(old_versions[:-1]).copy()
        else:
            current.insert(rng.randrange(len(current)+1), f"key_{next_key} = {rng.randint(0, 100)}\n")
            next_key += 1
        if current == before:
            current.append(f"key_{next_key} = {rng.randint(0, 100)}\n")
            next_key += 1
        lines.append(f"COMMIT {step + 1}\n{patch(before, current)}")
        old_versions.append(current.copy())
    lines.append("FINAL\n" + "".join(current))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-samples', type=int, default=100)
    parser.add_argument('--min-depth', type=int, default=1)
    parser.add_argument('--max-depth', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', default='-', help='JSONL path, or - for stdout')
    parser.add_argument('--width', type=int, default=4, help='initial synthetic config lines')
    parser.add_argument('--repo', help='optional path to an existing local Git repository')
    parser.add_argument('--history-limit', type=int, default=1000)
    args = parser.parse_args()
    if args.num_samples < 1 or not 1 <= args.min_depth <= args.max_depth:
        parser.error('require num-samples >= 1 and 1 <= min-depth <= max-depth')
    if args.width < 1:
        parser.error('width must be positive')
    if args.repo and args.history_limit <= args.max_depth:
        parser.error('history-limit must exceed max-depth')
    rng = random.Random(args.seed)
    if args.repo:
        try:
            args.commits = git(args.repo, "rev-list", "--first-parent", f"--max-count={args.history_limit}", "HEAD").splitlines()
        except (OSError, subprocess.CalledProcessError) as error:
            parser.error(str(error))
        if len(args.commits) <= args.max_depth:
            parser.error('not enough commits for requested max-depth')
    out = sys.stdout if args.output == '-' else open(args.output, 'w', encoding='utf-8')
    try:
        for _ in range(args.num_samples):
            depth = rng.randint(args.min_depth, args.max_depth)
            text = generate(rng, depth, args)
            record = {'source': 'git_diff_history', 'depth': depth, 'text': text}
            print(json.dumps(record, ensure_ascii=False), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == '__main__':
    main()
