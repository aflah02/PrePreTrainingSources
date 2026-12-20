"""Generate SQLite multi-hop relational join examples. Depth = number of joined edge tables."""

import argparse
import json
import random
import sys
import sqlite3


def generate(rng, depth, args):
    lines = ["CREATE TABLE edge (level INTEGER, src INTEGER, dst INTEGER);"]
    rows = []
    for level in range(depth):
        destinations = list(range(args.width))
        rng.shuffle(destinations)
        rows.extend((level, src, dst) for src, dst in enumerate(destinations))
    rng.shuffle(rows)
    lines += [f"INSERT INTO edge VALUES ({level}, {src}, {dst});" for level, src, dst in rows]
    start = rng.randrange(args.width)
    # Each edge is a permutation; follow the unique route starting at e0.src.
    query = "SELECT " + ", ".join(["e0.src"] + [f"e{i}.dst" for i in range(depth)])
    query += "\nFROM edge AS e0"
    for i in range(1, depth):
        query += f"\nJOIN edge AS e{i} ON e{i}.src = e{i-1}.dst AND e{i}.level = {i}"
    query += f"\nWHERE e0.level = 0 AND e0.src = {start}"
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE edge (level INTEGER, src INTEGER, dst INTEGER)")
        db.executemany("INSERT INTO edge VALUES (?, ?, ?)", rows)
        result = db.execute(query).fetchall()
    lines += [query + ";", "=> " + json.dumps(result)]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-samples', type=int, default=100)
    parser.add_argument('--min-depth', type=int, default=1)
    parser.add_argument('--max-depth', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', default='-', help='JSONL path, or - for stdout')
    parser.add_argument('--width', type=int, default=5, help='entities per level')
    args = parser.parse_args()
    if args.num_samples < 1 or not 1 <= args.min_depth <= args.max_depth:
        parser.error('require num-samples >= 1 and 1 <= min-depth <= max-depth')
    if args.width < 2 or args.max_depth > 64:
        parser.error('require width >= 2 and max-depth <= 64 (SQLite join limit)')
    rng = random.Random(args.seed)
    out = sys.stdout if args.output == '-' else open(args.output, 'w', encoding='utf-8')
    try:
        for _ in range(args.num_samples):
            depth = rng.randint(args.min_depth, args.max_depth)
            text = generate(rng, depth, args)
            record = {'source': 'relational_joins', 'depth': depth, 'text': text}
            print(json.dumps(record, ensure_ascii=False), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == '__main__':
    main()
