"""Verify LTL benchmark instances and write their manifest.

Usage:
    python3 LTL/verify.py <instance.json>...            verify, print one CSV line per file
    python3 LTL/verify.py --manifest <dir> <out.csv>    verify every instance under <dir>, write the manifest

Checks, for every instance:
  - required fields of format 2.0 and consistent counts;
  - every proposition has a 0/1 list of the same length in each trace, cycles are not empty;
  - every lasso is in canonical form, and all lassos are distinct infinite traces;
  - max_length_traces is the largest |prefix| + |cycle| and is at most 64;
  - if there is a generating formula: Spot parses it, every positive lasso satisfies it
    and every negative lasso violates it.
"""

import csv
import hashlib
import json
import os
import sys

import spot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lasso as la  # noqa: E402

REQUIRED = [
    "format_version", "name", "family", "trace_type", "atomic_propositions", "positive_traces",
    "negative_traces", "number_positive_traces", "number_negative_traces", "number_traces",
    "max_length_traces", "generating_formula", "generating_formula_size", "trace_info", "generation",
]

MANIFEST_FIELDS = [
    "path", "sha256", "family", "name", "length", "number_of_traces", "number_atomic_propositions",
    "number_positive_traces", "number_negative_traces", "max_length_traces", "generating_formula_size",
    "guided_positive", "guided_negative", "trivial_separator", "verified", "message",
]


def check(inst):
    for k in REQUIRED:
        if k not in inst:
            return f"missing field {k}"
    if inst["trace_type"] != "infinite":
        return "trace_type is not infinite"
    ap = inst["atomic_propositions"]
    P, N = inst["positive_traces"], inst["negative_traces"]
    if len(P) != inst["number_positive_traces"] or len(N) != inst["number_negative_traces"]:
        return "trace counts do not match"
    if inst["number_traces"] != len(P) + len(N):
        return "number_traces does not match"
    if len(inst["trace_info"]["positive"]) != len(P) or len(inst["trace_info"]["negative"]) != len(N):
        return "trace_info does not match"
    lassos = []
    for t in P + N:
        for part in ("prefix", "cycle"):
            if set(t[part]) != set(ap):
                return f"{part} propositions differ from atomic_propositions"
            ls = {len(v) for v in t[part].values()}
            if len(ls) != 1:
                return f"{part} lengths differ between propositions"
            if any(x not in (0, 1) for v in t[part].values() for x in v):
                return "non 0/1 value"
        l = la.lasso_from_json(t, ap)
        if not l[1]:
            return "empty cycle"
        if la.canonical(*l) != l:
            return "lasso not in canonical form"
        lassos.append(l)
    if len(set(lassos)) != len(lassos):
        return "duplicate traces"
    mx = max(len(p) + len(c) for p, c in lassos)
    if inst["max_length_traces"] != mx or mx > 64:
        return "max_length_traces wrong or above 64"
    fs = inst["generating_formula"]
    if fs is not None:
        f = spot.formula(fs)
        aut = la.translate(f, ap)
        for i, l in enumerate(lassos):
            if la.accepts(aut, *l, ap) != (i < len(P)):
                return f"trace {i} mislabelled by the generating formula"
    return ""


def row(path, root):
    raw = open(path, "rb").read()
    inst = json.loads(raw)
    try:
        msg = check(inst)
    except Exception as e:  # report and continue
        msg = f"exception: {e!r}"
    g = inst.get("generation", {})
    ti = inst.get("trace_info", {"positive": [], "negative": []})
    return {
        "path": os.path.relpath(path, root),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "family": inst.get("family"),
        "name": inst.get("name"),
        "length": g.get("length"),
        "number_of_traces": g.get("number_of_traces"),
        "number_atomic_propositions": len(inst.get("atomic_propositions", [])),
        "number_positive_traces": inst.get("number_positive_traces"),
        "number_negative_traces": inst.get("number_negative_traces"),
        "max_length_traces": inst.get("max_length_traces"),
        "generating_formula_size": inst.get("generating_formula_size"),
        "guided_positive": sum(t["guided"] for t in ti["positive"]),
        "guided_negative": sum(t["guided"] for t in ti["negative"]),
        "trivial_separator": inst.get("trivial_separator") or "",
        "verified": int(msg == ""),
        "message": msg,
    }


def main():
    if sys.argv[1] == "--manifest":
        root, out = sys.argv[2], sys.argv[3]
        paths = sorted(
            os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f.endswith(".json")
        )
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, MANIFEST_FIELDS)
            w.writeheader()
            for p in paths:
                w.writerow(row(p, root))
    else:
        w = csv.DictWriter(sys.stdout, MANIFEST_FIELDS)
        for p in sys.argv[1:]:
            w.writerow(row(p, os.path.dirname(p)))


if __name__ == "__main__":
    main()
