"""Discrete neural cellular automata from Lee et al. (2026).

Standalone NumPy adaptation of the paper and MIT-licensed reference:
https://arxiv.org/abs/2603.10055
https://github.com/danihyunlee/nca-pre-pretraining
"""

import argparse
import gzip
import json
import math
import sys

import numpy as np


def lecun_normal(rng, shape, fan_in):
    # Flax's default convolution kernel initializer: truncated standard
    # normal, corrected for truncation and scaled by sqrt(1 / fan_in).
    weights = rng.normal(size=shape)
    invalid = np.abs(weights) > 2
    while invalid.any():
        weights[invalid] = rng.normal(size=int(invalid.sum()))
        invalid = np.abs(weights) > 2
    return (weights / (0.879625661 * math.sqrt(fan_in))).astype(np.float32)


def sample_rule(rng, colors, pad_channels):
    # Frozen random transition network: 3x3 convolution -> 4 channels,
    # 1x1 convolution -> 16 hidden units, ReLU, 1x1 -> color logits.
    channels = colors + 2 if pad_channels else colors
    return (
        lecun_normal(rng, (9 * channels, 4), 9 * channels),
        lecun_normal(rng, (4, 16), 4),
        lecun_normal(rng, (16, colors), 16),
    )


def initial_grid(rng, size, colors, preset):
    if preset == "paper":
        return rng.integers(colors, size=(size, size))
    # The released code draws one random categorical distribution per grid.
    logits = rng.normal(size=colors)
    return np.argmax(logits + rng.gumbel(size=(size, size, colors)), axis=-1)


def step(rng, grid, rule, colors, temperature, pad_channels, identity_bias):
    size = grid.shape[0]
    state = np.eye(colors, dtype=np.float32)[grid]
    channel_pad = (1, 1) if pad_channels else (0, 0)
    padded = np.pad(state, ((1, 1), (1, 1), channel_pad), mode="wrap")
    # Row-major spatial neighborhoods with channels in the innermost axis.
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))
    neighborhoods = windows.transpose(0, 1, 3, 4, 2).reshape(size, size, -1)
    w1, w2, w3 = rule
    logits = np.maximum(0, neighborhoods @ w1 @ w2) @ w3
    logits += identity_bias * state
    # Gumbel-max is categorical sampling with softmax(logits / temperature).
    if temperature > 0:
        logits += temperature * rng.gumbel(size=logits.shape).astype(np.float32)
    return logits.argmax(axis=-1)


def encode_grid(grid, colors, patch):
    # Nonoverlapping patches, encoded as little-endian base-colors integers.
    n = grid.shape[0] // patch
    patches = grid.reshape(n, patch, n, patch).transpose(0, 2, 1, 3)
    digits = patches.reshape(n * n, patch * patch)
    powers = np.array([colors ** i for i in range(patch * patch)], dtype=np.int64)
    return (digits @ powers).astype("<i4")


def rollout(rng, rule, frames, args):
    grid = initial_grid(rng, args.grid, args.colors, args.preset)
    pad_channels = args.preset == "release"
    encoded = []
    stop = args.burn_in + (frames - 1) * args.stride
    for t in range(stop + 1):
        if t >= args.burn_in and (t - args.burn_in) % args.stride == 0:
            encoded.append(encode_grid(grid, args.colors, args.patch))
        if t < stop:
            grid = step(rng, grid, rule, args.colors, args.temperature,
                        pad_channels, args.identity_bias)
    return np.stack(encoded)


def gzip_ratio(encoded):
    # Match the released filter: raw int32 patch IDs, without grid delimiters.
    raw = encoded.astype("<i4").tobytes()
    return len(gzip.compress(raw, compresslevel=9, mtime=0)) / len(raw)


def generate(rng, frames, args):
    # Screen each frozen rule on a separate short trajectory, then sample a
    # fresh initial condition under that rule for the training document.
    for _ in range(args.max_attempts):
        rule = sample_rule(rng, args.colors, args.preset == "release")
        score = gzip_ratio(rollout(rng, rule, args.screen_frames, args))
        if args.min_gzip < score < args.max_gzip:
            break
    else:
        raise RuntimeError("no accepted NCA rule; widen gzip bounds or increase --max-attempts")

    encoded = rollout(rng, rule, frames, args)
    start = args.colors ** (args.patch ** 2)
    end = start + 1
    tokens = [token for frame in encoded for token in [start, *frame.tolist(), end]]
    if args.seq_length is not None:
        tokens = tokens[:args.seq_length]
    return tokens, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--preset", choices=["release", "paper"], default="release")
    parser.add_argument("--grid", type=int, default=12)
    parser.add_argument("--colors", type=int, default=10)
    parser.add_argument("--patch", type=int, default=2)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--burn-in", type=int)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--identity-bias", type=float, default=0.0)
    parser.add_argument("--min-gzip", type=float, default=0.5)
    parser.add_argument("--max-gzip", type=float, default=1.0)
    parser.add_argument("--screen-frames", type=int, default=10)
    parser.add_argument("--max-attempts", type=int, default=1000)
    parser.add_argument("--seq-length", type=int, help="exact number of tokens (default 1024)")
    parser.add_argument("--min-depth", type=int, help="minimum number of complete frames")
    parser.add_argument("--max-depth", type=int, help="maximum number of complete frames")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="-", help="JSONL path, or - for stdout")
    args = parser.parse_args()

    if args.num_samples < 1 or args.grid < 1 or args.colors < 2 or args.patch < 1:
        parser.error("require positive num-samples, grid, patch, and colors >= 2")
    if args.grid % args.patch or args.colors ** (args.patch ** 2) + 1 > 2**31 - 1:
        parser.error("grid must be divisible by patch; vocabulary must fit in int32")
    args.temperature = args.temperature if args.temperature is not None else (
        1e-4 if args.preset == "release" else 1e-3
    )
    args.burn_in = args.burn_in if args.burn_in is not None else (
        10 if args.preset == "release" else 0
    )
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("temperature must be finite and nonnegative")
    if args.burn_in < 0 or min(args.stride, args.screen_frames, args.max_attempts) < 1:
        parser.error("require burn-in >= 0 and positive stride, screen-frames, max-attempts")
    if not 0 <= args.min_gzip < args.max_gzip or not math.isfinite(args.identity_bias):
        parser.error("require 0 <= min-gzip < max-gzip and finite identity-bias")

    frame_length = (args.grid // args.patch) ** 2 + 2
    if args.min_depth is None and args.max_depth is None:
        args.seq_length = 1024 if args.seq_length is None else args.seq_length
        if args.seq_length < 1:
            parser.error("seq-length must be positive")
        args.min_depth = args.max_depth = math.ceil(args.seq_length / frame_length)
    else:
        if args.seq_length is not None:
            parser.error("choose either seq-length or min-depth/max-depth")
        if args.min_depth is None:
            args.min_depth = args.max_depth
        if args.max_depth is None:
            args.max_depth = args.min_depth
        if not 1 <= args.min_depth <= args.max_depth:
            parser.error("require 1 <= min-depth <= max-depth")

    rng = np.random.default_rng(args.seed)
    out = sys.stdout if args.output == "-" else open(args.output, "w", encoding="utf-8")
    try:
        for _ in range(args.num_samples):
            depth = int(rng.integers(args.min_depth, args.max_depth + 1))
            tokens, score = generate(rng, depth, args)
            record = {
                "source": "neural_cellular_automata",
                "depth": depth,
                "preset": args.preset,
                "grid": args.grid,
                "patch": args.patch,
                "colors": args.colors,
                "gzip_ratio": score,
                "tokens": tokens,
                "text": " ".join(map(str, tokens)),
            }
            print(json.dumps(record), file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == "__main__":
    main()
