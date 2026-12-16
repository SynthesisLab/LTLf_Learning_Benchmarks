"""Generate the LTL (infinite-trace) benchmark from config.json.

Usage:
    python3 LTL/generate.py list [--config LTL/config.json]
        prints one task per line: <Family>/<instance name>
    python3 LTL/generate.py one <Family>/<instance name> [--out LTL/instances]
        generates this instance into <out>/<Family>/<instance name>.json

`one` is deterministic: the sampling seed is derived from the instance name
(CRC32), and the formula of a parametric family is drawn with its own seed.
Running every task of `list` (in any order, in parallel) produces the full set;
make_manifest.py then lists what was produced.
"""

import argparse
import json
import os
import random
import sys
import zlib

import spot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import families as fam  # noqa: E402
import lasso as la  # noqa: E402


def _grid(cfg):
    for L in cfg["lengths"]:
        for N in cfg["numbers_of_traces"]:
            yield L, N


def tasks(cfg):
    F = cfg["families"]
    out = []
    for L, N in _grid(cfg):
        g = f"L{L}_N{N}"
        for s in F["DwyerPatterns"]["seeds"]:
            out += [f"DwyerPatterns/{name}_{g}_s{s}" for name in sorted(fam.DWYER)]
        for s in F["RecurrencePatterns"]["seeds"]:
            out += [f"RecurrencePatterns/{name}_{g}_s{s}" for name in sorted(fam.RECURRENCE)]
        c = F["RandomConjunctsFromBasis"]
        out += [f"RandomConjunctsFromBasis/c{n}_ap{m}_f{s}_{g}"
                for n in c["n_conjuncts"] for m in c["n_ap"] for s in c["seeds"]]
        c = F["RandomRecurrenceCombinations"]
        out += [f"RandomRecurrenceCombinations/k{n}_ap{m}_f{s}_{g}"
                for n in c["n_atoms"] for m in c["n_ap"] for s in c["seeds"]]
        for name in ("OrderedSequence", "RecurrentOrderedSequence"):
            c = F[name]
            out += [f"{name}/k{k}_ap{m}_f{s}_{g}" for k in c["k"] for m in c["n_ap"] for s in c["seeds"]]
        c = F["Hamming"]
        out += [f"Hamming/ap{m}_d{d}_s{s}_{g}" for m in c["n_ap"] for d in c["delta"] for s in c["seeds"]]
    return out


def _parse(task):
    family, name = task.split("/")
    parts = name.split("_")
    kv = {}
    for p in parts:
        for key in ("L", "N", "s", "f", "c", "k", "ap", "d"):
            if p.startswith(key) and p[len(key):].isdigit():
                kv.setdefault(key, int(p[len(key):]))
                break
    return family, name, kv


def formula_for(family, name, kv):
    """Returns (formula, ap, family parameters, source)."""
    if family == "DwyerPatterns":
        pattern = name.rsplit(f"_L{kv['L']}", 1)[0]
        f, ap = fam.dwyer(pattern)
        return f, ap, {"pattern": pattern}, fam.DWYER_SOURCE
    if family == "RecurrencePatterns":
        pattern = name.rsplit(f"_L{kv['L']}", 1)[0]
        f, ap = fam.recurrence(pattern)
        return f, ap, {"pattern": pattern}, "Manna and Pnueli hierarchy (recurrence, persistence)"
    if family == "RandomConjunctsFromBasis":
        f, ap = fam.random_conjuncts(kv["c"], kv["ap"], kv["f"])
        return f, ap, {"n_conjuncts": kv["c"], "n_ap": kv["ap"], "formula_seed": kv["f"]}, fam.DWYER_SOURCE
    if family == "RandomRecurrenceCombinations":
        f, ap = fam.random_recurrence_combination(kv["k"], kv["ap"], kv["f"])
        return f, ap, {"n_atoms": kv["k"], "n_ap": kv["ap"], "formula_seed": kv["f"]}, ""
    if family == "OrderedSequence":
        f, ap = fam.ordered_sequence(kv["k"], kv["ap"], kv["f"])
        return f, ap, {"k": kv["k"], "n_ap": kv["ap"], "formula_seed": kv["f"]}, ""
    if family == "RecurrentOrderedSequence":
        f, ap = fam.recurrent_ordered_sequence(kv["k"], kv["ap"], kv["f"])
        return f, ap, {"k": kv["k"], "n_ap": kv["ap"], "formula_seed": kv["f"]}, ""
    raise ValueError(family)


def hamming(n_ap, delta, n_neg, length, min_cycle, tries_factor=100):
    """One random positive lasso; negatives obtained by flipping between 1 and
    `delta` positions of a single proposition in its representation
    (prefix, cycle), as in the LTLf Hamming family. A flip in the cycle changes
    infinitely many positions of the infinite trace."""
    ap = [f"a{i}" for i in range(n_ap)]
    prefix, cycle = la.random_lasso(n_ap, length, min_cycle)
    positive = la.canonical(prefix, cycle)
    pos = [(positive, (len(prefix), len(cycle)), False)]
    word = [list(x) for x in list(positive[0]) + list(positive[1])]
    p = len(positive[0])
    seen = {positive}
    neg = []
    for _ in range(tries_factor * n_neg):
        if len(neg) == n_neg:
            break
        w = [x[:] for x in word]
        i = random.randrange(n_ap)
        for j in random.sample(range(len(w)), random.randint(1, min(delta, len(w)))):
            w[j][i] = 1 - w[j][i]
        c = la.canonical(w[:p], w[p:])
        if c not in seen:
            seen.add(c)
            neg.append((c, (p, len(w) - p), False))
    if len(neg) < n_neg:
        raise la.SamplingError(f"only {len(neg)} distinct negatives at distance <= {delta}")
    return ap, pos, neg


def make_instance(task, cfg):
    family, name, kv = _parse(task)
    L, N, min_cycle = kv["L"], kv["N"], cfg["min_cycle"]
    seed = zlib.crc32(task.encode())
    random.seed(seed)
    if family == "Hamming":
        ap, pos, neg = hamming(kv["ap"], kv["d"], N, L, min_cycle)
        f, params, source = None, {"n_ap": kv["ap"], "delta": kv["d"], "instance_seed": kv["s"]}, ""
    else:
        f, ap, params, source = formula_for(family, name, kv)
        pos, neg = la.sample_pos_neg(f, ap, N, N, L, min_cycle)
    fstr = fam.to_str(f) if f is not None else None
    fsize = fam.size(f) if f is not None else None
    lens = [len(c[0]) + len(c[1]) for c, _, _ in pos + neg]
    pos_l = [c for c, _, _ in pos]
    neg_l = [c for c, _, _ in neg]
    return {
        "format_version": cfg["format_version"],
        "name": name,
        "family": family,
        "trace_type": "infinite",
        "atomic_propositions": ap,
        "number_atomic_propositions": len(ap),
        "positive_traces": [la.lasso_to_json(c, ap) for c in pos_l],
        "negative_traces": [la.lasso_to_json(c, ap) for c in neg_l],
        "number_positive_traces": len(pos),
        "number_negative_traces": len(neg),
        "number_traces": len(pos) + len(neg),
        "max_length_traces": max(lens),
        "generating_formula": fstr,
        "generating_formula_size": fsize,
        "best_known": None if f is None else {"formula": fstr, "size": fsize, "source": "generating formula"},
        "smallest_known_formula": fstr,
        "trace_info": {
            "positive": [{"shape": list(sh), "guided": g} for _, sh, g in pos],
            "negative": [{"shape": list(sh), "guided": g} for _, sh, g in neg],
        },
        "trivial_separator": la.trivial_separator(pos_l, neg_l, ap),
        "generation": {
            "generator": "LTL/generate.py",
            "family_parameters": params,
            "length": L,
            "number_of_traces": N,
            "min_cycle": min_cycle,
            "seed": seed,
            "spot_version": spot.version(),
            "source": source,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "one"])
    ap.add_argument("task", nargs="?")
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "instances"))
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    if args.cmd == "list":
        print("\n".join(tasks(cfg)))
        return
    inst = make_instance(args.task, cfg)
    path = os.path.join(args.out, args.task + ".json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump(inst, fh)
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    main()
