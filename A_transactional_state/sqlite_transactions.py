"""Generate actual SQLite savepoint/commit/rollback traces. Depth = nested savepoints."""

import argparse
import json
import random
import sys
import sqlite3


def generate(rng, depth, args):
    with sqlite3.connect(":memory:", isolation_level=None) as db:
        db.execute("CREATE TABLE accounts (id INTEGER PRIMARY KEY, balance INTEGER)")
        initial = [(i, rng.randint(10, 100)) for i in range(args.width)]
        db.executemany("INSERT INTO accounts VALUES (?, ?)", initial)
        lines = ["CREATE TABLE accounts (id INTEGER PRIMARY KEY, balance INTEGER);"]
        lines += [f"INSERT INTO accounts VALUES ({i}, {v});" for i, v in initial]

        def execute(sql):
            cursor = db.execute(sql)
            lines.append(sql + ";")
            if cursor.description:
                lines.append("=> " + json.dumps(cursor.fetchall()))

        execute("BEGIN")
        for level in range(depth):
            execute(f"SAVEPOINT s{level}")
            a, b = rng.sample(range(args.width), 2)
            amount = rng.randint(1, 10)
            execute(f"UPDATE accounts SET balance = balance - {amount} WHERE id = {a}")
            execute(f"UPDATE accounts SET balance = balance + {amount} WHERE id = {b}")
            execute("SELECT * FROM accounts ORDER BY id")
        for level in reversed(range(depth)):
            if rng.random() < 0.5:
                execute(f"ROLLBACK TO s{level}")
            execute(f"RELEASE s{level}")
            execute("SELECT * FROM accounts ORDER BY id")
        execute(rng.choice(["COMMIT", "ROLLBACK"]))
        execute("SELECT * FROM accounts ORDER BY id")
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
            record = {'source': 'sqlite_transactions', 'depth': depth, 'text': text}
            print(json.dumps(record, ensure_ascii=False), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == '__main__':
    main()
