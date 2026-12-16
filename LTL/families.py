"""Formula families of the LTL (infinite-trace) benchmark.

Every family returns formulas as Spot formulas over an explicit alphabet. They
are written to instances with `to_str`, which prints a fully parenthesised
formula in the common syntax of Spot and Bolt (see README.md, "Formula
syntax"), and measured with `size`.
"""

import random

import spot

# ---------------------------------------------------------------------------
# Printing and size


def _unabbreviate(f: spot.formula) -> spot.formula:
    # W, M and xor are not in the common grammar: rewrite them with U, R, &, |, !.
    return spot.unabbreviate(f, "WM^")


def to_str(f: spot.formula) -> str:
    """Fully parenthesised formula, readable by Spot and by Bolt."""
    f = _unabbreviate(f)

    def go(g):
        k = g.kind()
        if k == spot.op_tt:
            return "true"
        if k == spot.op_ff:
            return "false"
        if k == spot.op_ap:
            return g.ap_name()
        if k == spot.op_Not:
            return f"!{go(g[0])}"
        if k in (spot.op_X, spot.op_strong_X):
            return f"X({go(g[0])})"
        if k == spot.op_F:
            return f"F({go(g[0])})"
        if k == spot.op_G:
            return f"G({go(g[0])})"
        binop = {spot.op_U: "U", spot.op_R: "R", spot.op_Implies: "->", spot.op_Equiv: "<->"}
        if k in binop:
            return f"({go(g[0])} {binop[k]} {go(g[1])})"
        nop = {spot.op_And: "&", spot.op_Or: "|"}
        if k in nop:
            return "(" + f" {nop[k]} ".join(go(c) for c in g) + ")"
        raise ValueError(f"unsupported operator in {g}")

    return go(f)


def size(f: spot.formula) -> int:
    """Number of nodes of the syntax tree of to_str(f), with binary & and |
    (an n-ary conjunction counts as n - 1 binary nodes)."""
    f = _unabbreviate(f)

    def go(g):
        k = g.kind()
        if k in (spot.op_tt, spot.op_ff, spot.op_ap):
            return 1
        if k in (spot.op_And, spot.op_Or):
            return sum(go(c) for c in g) + len(g) - 1
        return 1 + sum(go(c) for c in g)

    return go(f)


def is_trivial(f: spot.formula) -> bool:
    """True if f is unsatisfiable or valid."""
    return spot.translate(f).is_empty() or spot.translate(spot.formula.Not(f)).is_empty()


# ---------------------------------------------------------------------------
# Dwyer et al. specification patterns, LTL versions (5 patterns x 5 scopes).
# P, S: the propositions of the pattern; Q, R: the propositions of the scope.

DWYER = {
    "absence_globally": "G !P",
    "absence_before": "F R -> (!P U R)",
    "absence_after": "G (Q -> G !P)",
    "absence_between": "G ((Q & !R & F R) -> (!P U R))",
    "absence_afteruntil": "G ((Q & !R) -> (!P W R))",
    "existence_globally": "F P",
    "existence_before": "!R W (P & !R)",
    "existence_after": "G !Q | F (Q & F P)",
    "existence_between": "G ((Q & !R) -> (!R W (P & !R)))",
    "existence_afteruntil": "G ((Q & !R) -> (!R U (P & !R)))",
    "universality_globally": "G P",
    "universality_before": "F R -> (P U R)",
    "universality_after": "G (Q -> G P)",
    "universality_between": "G ((Q & !R & F R) -> (P U R))",
    "universality_afteruntil": "G ((Q & !R) -> (P W R))",
    "precedence_globally": "!P W S",
    "precedence_before": "F R -> (!P U (S | R))",
    "precedence_after": "G !Q | F (Q & (!P W S))",
    "precedence_between": "G ((Q & !R & F R) -> (!P U (S | R)))",
    "precedence_afteruntil": "G ((Q & !R) -> (!P W (S | R)))",
    "response_globally": "G (P -> F S)",
    "response_before": "F R -> ((P -> (!R U (S & !R))) U R)",
    "response_after": "G (Q -> G (P -> F S))",
    "response_between": "G ((Q & !R & F R) -> ((P -> (!R U (S & !R))) U R))",
    "response_afteruntil": "G ((Q & !R) -> ((P -> (!R U (S & !R))) W R))",
}
DWYER_SOURCE = "https://doi.org/10.1145/302405.302672"
DWYER_AP = ["p", "q", "r", "s"]
_DWYER_MAP = {"P": "p", "Q": "q", "R": "r", "S": "s"}


def _instantiate(template: str, mapping: dict) -> spot.formula:
    out = []
    for ch in template:
        out.append(mapping.get(ch, ch) if ch in "PQRS" else ch)
    return spot.formula("".join(out))


def dwyer(name: str):
    """Pattern `name` over the alphabet p, q, r, s."""
    return _instantiate(DWYER[name], _DWYER_MAP), list(DWYER_AP)


# ---------------------------------------------------------------------------
# Recurrence, persistence, fairness: properties of infinite traces.

RECURRENCE = {
    "recurrence": "G F p",
    "persistence": "F G p",
    "two_recurrences": "G F p & G F q",
    "fairness": "G F p -> G F q",
    "persistence_or_recurrence": "F G p | G F q",
    "recurrence_equivalence": "G F p <-> G F q",
    "next_response": "G (p -> X F q)",
    "chained_response": "G (p -> F (q & F r))",
}
RECURRENCE_AP = ["p", "q", "r"]


def recurrence(name: str):
    return spot.formula(RECURRENCE[name]), list(RECURRENCE_AP)


# ---------------------------------------------------------------------------
# Parametric families. Each draws its formula from a dedicated random generator
# seeded with `seed`, and redraws while the formula is unsatisfiable or valid.

MAX_REDRAWS = 100


def _literal(rng, ap):
    a = rng.choice(ap)
    return f"!{a}" if rng.random() < 0.5 else a


def random_conjuncts(n_conjuncts: int, n_ap: int, seed: int):
    """Conjunction of `n_conjuncts` Dwyer patterns, each with its propositions
    renamed into a0, ..., a{n_ap-1} at random. Each conjunct is parenthesised."""
    rng = random.Random(seed)
    ap = [f"a{i}" for i in range(n_ap)]
    # Only the patterns with at most n_ap distinct propositions can be renamed injectively.
    names = sorted(n for n in DWYER if len({c for c in DWYER[n] if c in "PQRS"}) <= n_ap)
    for _ in range(MAX_REDRAWS):
        conj = []
        for name in rng.choices(names, k=n_conjuncts):
            letters = sorted({c for c in DWYER[name] if c in "PQRS"})
            mapping = dict(zip(letters, rng.sample(ap, k=len(letters))))
            conj.append(_instantiate(DWYER[name], mapping))
        f = spot.formula.And(conj)
        if not is_trivial(f):
            return f, ap
    raise RuntimeError("no non-trivial formula found")


_ATOMS = [
    lambda l1, l2: f"G F {l1}",
    lambda l1, l2: f"F G {l1}",
    lambda l1, l2: f"G ({l1} -> F {l2})",
    lambda l1, l2: f"G ({l1} -> X {l2})",
    lambda l1, l2: f"F {l1}",
    lambda l1, l2: f"G {l1}",
]


def random_recurrence_combination(n_atoms: int, n_ap: int, seed: int):
    """Random Boolean combination (a random binary tree of & and |) of
    `n_atoms` atoms among G F l, F G l, G(l -> F l'), G(l -> X l'), F l, G l,
    with literals l, l' over a0, ..., a{n_ap-1}."""
    rng = random.Random(seed)
    ap = [f"a{i}" for i in range(n_ap)]
    for _ in range(MAX_REDRAWS):
        parts = [rng.choice(_ATOMS)(_literal(rng, ap), _literal(rng, ap)) for _ in range(n_atoms)]
        while len(parts) > 1:
            i = rng.randrange(len(parts) - 1)
            op = rng.choice(["&", "|"])
            parts[i:i + 2] = [f"({parts[i]}) {op} ({parts[i + 1]})"]
        f = spot.formula(parts[0])
        if not is_trivial(f):
            return f, ap
    raise RuntimeError("no non-trivial formula found")


def ordered_sequence(k: int, n_ap: int, seed: int):
    """F (l1 & F (l2 & ... F lk)): the literals l1, ..., lk occur in this order."""
    rng = random.Random(seed)
    ap = [f"a{i}" for i in range(n_ap)]
    lits = [_literal(rng, ap) for _ in range(k)]
    s = lits[-1]
    for lit in reversed(lits[:-1]):
        s = f"{lit} & F ({s})"
    return spot.formula(f"F ({s})"), ap


def recurrent_ordered_sequence(k: int, n_ap: int, seed: int):
    """G F (l1 & F (l2 & ... F lk)): the ordered sequence occurs infinitely often."""
    f, ap = ordered_sequence(k, n_ap, seed)
    return spot.formula.G(f), ap
