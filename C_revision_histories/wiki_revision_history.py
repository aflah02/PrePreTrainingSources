"""Generate document edits/reverts, or extract revisions from a local MediaWiki history XML export. Depth = edits."""

import argparse
import json
import random
import sys
import bz2
import difflib
import xml.etree.ElementTree as ET


def load_pages(path, max_pages, min_versions):
    # Standard MediaWiki XML exports can be plain XML or .bz2 compressed.
    opener = bz2.open if path.endswith(".bz2") else open
    pages = []
    with opener(path, "rb") as stream:
        for _, element in ET.iterparse(stream, events=("end",)):
            if element.tag.split("}")[-1] != "page":
                continue
            versions = []
            for revision in element.findall("{*}revision"):
                node = revision.find("{*}text")
                if node is not None and node.text is not None:
                    versions.append([line + "\n" for line in node.text.splitlines()])
                else:
                    # Do not silently bridge a redacted or unavailable revision.
                    if len(versions) >= min_versions:
                        pages.append(versions)
                    versions = []
            if len(versions) >= min_versions:
                pages.append(versions)
            element.clear()
            if len(pages) >= max_pages:
                break
    return pages[:max_pages]


def generate(rng, depth, args):
    if args.xml:
        versions = rng.choice(args.pages)
        start = rng.randrange(len(versions) - depth)
        versions = versions[start:start+depth+1]
    else:
        # Synthetic fact entries; no external text or teacher model needed.
        current = [f"Fact {i}: value {rng.randint(0, 99)}.\n" for i in range(args.width)]
        versions = [current.copy()]
        next_id = args.width
        for _ in range(depth):
            before = current.copy()
            op = rng.choice(["replace", "add", "remove", "revert"])
            if op == "replace" and current:
                i = rng.randrange(len(current))
                current[i] = current[i].split(":")[0] + f": value {rng.randint(100, 199)}.\n"
            elif op == "remove" and len(current) > 1:
                del current[rng.randrange(len(current))]
            elif op == "revert" and len(versions) > 1:
                current = rng.choice(versions[:-1]).copy()
            else:
                current.append(f"Fact {next_id}: value {rng.randint(0, 99)}.\n")
                next_id += 1
            if current == before:
                current.append(f"Fact {next_id}: value {rng.randint(0, 99)}.\n")
                next_id += 1
            versions.append(current.copy())

    lines = ["INITIAL\n" + "".join(versions[0])]
    for i, (before, after) in enumerate(zip(versions, versions[1:]), 1):
        diff = "".join(difflib.unified_diff(before, after, fromfile=f"revision-{i-1}", tofile=f"revision-{i}"))
        lines.append(f"REVISION {i}\n{diff}")
    lines.append("FINAL\n" + "".join(versions[-1]))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-samples', type=int, default=100)
    parser.add_argument('--min-depth', type=int, default=1)
    parser.add_argument('--max-depth', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', default='-', help='JSONL path, or - for stdout')
    parser.add_argument('--width', type=int, default=4, help='initial synthetic fact lines')
    parser.add_argument('--xml', help='optional local MediaWiki XML or XML.bz2 history dump')
    parser.add_argument('--max-pages', type=int, default=100, help='maximum qualifying revision runs to load')
    args = parser.parse_args()
    if args.num_samples < 1 or not 1 <= args.min_depth <= args.max_depth:
        parser.error('require num-samples >= 1 and 1 <= min-depth <= max-depth')
    if args.width < 1 or args.max_pages < 1:
        parser.error('width and max-pages must be positive')
    rng = random.Random(args.seed)
    if args.xml:
        args.pages = load_pages(args.xml, args.max_pages, args.max_depth + 1)
        if not args.pages:
            parser.error('no consecutive revision runs long enough for max-depth')
    out = sys.stdout if args.output == '-' else open(args.output, 'w', encoding='utf-8')
    try:
        for _ in range(args.num_samples):
            depth = rng.randint(args.min_depth, args.max_depth)
            text = generate(rng, depth, args)
            record = {'source': 'wiki_revision_history', 'depth': depth, 'text': text}
            print(json.dumps(record, ensure_ascii=False), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == '__main__':
    main()
