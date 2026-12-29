#!/usr/bin/env python3
"""The deepest stack chain under a function, from GCC's own call graph.

Usage: python3 scripts/stack_chain.py FILE.ci FUNCTION [FUNCTION ...]

FILE.ci is what `g++ -fcallgraph-info=su` writes beside the object: a node for each
function with its frame, an edge for each call. For each FUNCTION (an `extern "C"` name in
that file) this prints the largest sum of frames from it down to a leaf, and the chain
that gives it. A callee with no node of its own -- the C library, the compiler's runtime
-- counts as 0 and is marked.

Exits 1 when the sum would not be a bound: recursion, or a frame whose size the compiler
does not know.
"""
import re
import sys


def load(path):
    frames, calls = {}, {}
    for line in open(path, encoding="utf-8"):
        node = re.match(r'node: \{ title: "(.*?)" label: "(.*?)"', line)
        edge = re.match(r'edge: \{ sourcename: "(.*?)" targetname: "(.*?)"', line)
        if node:
            label = node[2].split("\\n")
            size = re.match(r"(\d+) bytes \((.*)\)", label[2]) if len(label) > 2 else None
            if size and size[2] != "static" and "bounded" not in size[2]:
                sys.exit(f"{path}: {label[0]} has a frame of unknown size ({size[2]})")
            name = label[0].split("(")[0].split("::")[-1].split()[-1]
            frames[node[1]] = (name, int(size[1]) if size else None)
        elif edge:
            calls.setdefault(edge[1], set()).add(edge[2])
    return frames, calls


def deepest(frames, calls, node, above=()):
    if node in above:
        sys.exit(f"{frames[node][0]} calls itself, so its stack has no bound here")
    name, size = frames.get(node, (node, None))
    below = max((deepest(frames, calls, c, above + (node,)) for c in calls.get(node, ())),
                default=(0, []))
    label = f"{name} {size}" if size is not None else f"{name} (not counted)"
    return (size or 0) + below[0], [label] + below[1]


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    frames, calls = load(sys.argv[1])
    for function in sys.argv[2:]:
        if function not in frames:
            sys.exit(f"{sys.argv[1]}: no function {function}")
        total, chain = deepest(frames, calls, function)
        print(f"{total}\t{function}\t{' > '.join(chain)}")


if __name__ == "__main__":
    main()
