"""Lassos (ultimately periodic infinite traces) and their sampling with Spot.

A lasso is a pair (prefix, cycle) of lists of letters, denoting the infinite
trace prefix . cycle^omega. A letter is a tuple of 0/1 values, one per atomic
proposition, in the order of the instance's `atomic_propositions`.

Canonical form. The same infinite trace has many representations, for
instance (u, v), (u, v v) and (u v[0], v[1:] v[0]). Every lasso is reduced to
its canonical form before it is stored, deduplicated or measured: the cycle is
replaced by its primitive root, then the prefix is shortened as long as its
last letter equals the last letter of the cycle, rotating the cycle
accordingly. Two lassos denote the same infinite trace if and only if their
canonical forms are equal.

Sampling. A trace of a class (positive or negative) is drawn as follows:
a cycle length q is drawn uniformly in [min_cycle, length], the prefix length
is p = length - q, a lasso of shape (p, q) is drawn uniformly at random, and
it is reduced to its canonical form. So the canonical length |prefix| + |cycle|
is at most `length`, and the shape of every stored trace is recorded. Each
lasso is labelled with Spot (rejection sampling).

When one class is too rare for rejection sampling within the budget, the
missing traces are drawn by guided sampling: the formula (or its negation) is
compiled into a state-based Buchi automaton, and an accepting lasso run that
closes after one pass through the cycle is drawn uniformly at random, with a
uniform letter on each transition. Guided sampling only produces lassos of the
right class, but it is biased (some lassos only have runs that close after
several passes through the cycle), so every trace carries a `guided` flag.
"""

import os
import random
import sys

import numpy as np
import spot

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sample import AutomatonCache, Ordering, count_satisfying_assignments, sample_letter_from_BDD  # noqa: E402

# Automata larger than this are not used for guided sampling (dense big-integer matrices).
MAX_STATES = 120


class SamplingError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Canonical form


def canonical(prefix, cycle):
    """Canonical form of the lasso prefix . cycle^omega (tuples of letter tuples)."""
    u = [tuple(a) for a in prefix]
    v = [tuple(a) for a in cycle]
    assert v, "empty cycle"
    q = len(v)
    for d in range(1, q + 1):
        if q % d == 0 and v == v[:d] * (q // d):
            v = v[:d]
            break
    while u and u[-1] == v[-1]:
        u.pop()
        v = [v[-1]] + v[:-1]
    return tuple(u), tuple(v)


def letter_at(prefix, cycle, i):
    if i < len(prefix):
        return prefix[i]
    return cycle[(i - len(prefix)) % len(cycle)]


# ---------------------------------------------------------------------------
# Spot membership


def _letter_str(v, ap):
    return "&".join(a if b else "!" + a for a, b in zip(ap, v))


def spot_word(prefix, cycle, ap) -> str:
    parts = [_letter_str(v, ap) for v in prefix]
    parts.append("cycle{" + ";".join(_letter_str(v, ap) for v in cycle) + "}")
    return ";".join(parts)


def translate(formula: spot.formula, ap):
    aut = spot.translate(formula)
    for a in ap:
        aut.register_ap(a)
    return aut


def accepts(aut, prefix, cycle, ap) -> bool:
    w = spot.parse_word(spot_word(prefix, cycle, ap), aut.get_dict())
    return aut.intersects(w.as_automaton())


# ---------------------------------------------------------------------------
# Guided sampling


def _weighted_choice(items, weights):
    """Exact weighted choice with (possibly huge) integer weights."""
    total = sum(weights)
    if total <= 0:
        raise SamplingError("empty choice")
    r = random.randrange(total)
    for item, w in zip(items, weights):
        if r < w:
            return item
        r -= w
    raise AssertionError("unreachable")


class LassoSampler:
    """Uniform sampler of accepting lasso runs (closing after one pass through
    the cycle) of a state-based Buchi automaton for `formula`."""

    def __init__(self, formula: spot.formula, ap, length: int):
        aut = spot.translate(formula, "BA", "sbacc")
        for a in ap:
            aut.register_ap(a)
        self.n = n = aut.num_states()
        if n > MAX_STATES:
            raise SamplingError(f"automaton too large for guided sampling ({n} states)")
        order = Ordering(aut.get_dict(), list(ap))
        if len(ap) != order.len():
            raise SamplingError("the alphabet does not match the BDD variables")
        self.cache = AutomatonCache(str(formula), list(ap), aut, length, order, {}, {}, {}, {})
        self.acc = [aut.state_is_accepting(s) for s in range(n)]
        self.init = aut.get_init_state_number()
        self.out = [[] for _ in range(n)]
        self.inc = [[] for _ in range(n)]
        M = np.zeros((n, n), dtype=object)
        for s in range(n):
            for e in aut.out(s):
                c = count_satisfying_assignments(e.cond, self.cache)
                if c:
                    self.out[s].append((e, c))
                    self.inc[e.dst].append((e, c))
                    M[s, e.dst] += c
        nonacc = np.array([0 if a else 1 for a in self.acc], dtype=object)
        Mna = M * nonacc[:, None] * nonacc[None, :]
        identity = np.identity(n, dtype=object)
        self.Mk = [identity]
        for _ in range(length):
            self.Mk.append(self.Mk[-1].dot(M))
        self.NAk = [None, M.copy()]
        p = identity
        for _ in range(2, length + 1):
            p = p.dot(Mna)
            self.NAk.append(p.dot(M))
        e0 = np.zeros(n, dtype=object)
        e0[self.init] = 1
        self.P = [e0]
        for _ in range(length):
            self.P.append(self.P[-1].dot(M))

    def _completions(self, u, s, k, flag):
        if k == 0:
            return 1 if (u == s and flag) else 0
        total = self.Mk[k][u, s]
        return total if flag else total - self.NAk[k][u, s]

    def weight(self, p, q):
        return sum(self.P[p][s] * self._completions(s, s, q, self.acc[s]) for s in range(self.n) if self.P[p][s])

    def sample(self, p, q):
        weights = [self.P[p][s] * self._completions(s, s, q, self.acc[s]) if self.P[p][s] else 0 for s in range(self.n)]
        s = _weighted_choice(range(self.n), weights)
        prefix = [None] * p
        cur = s
        for k in range(p, 0, -1):
            edges = [(e, c) for (e, c) in self.inc[cur] if self.P[k - 1][e.src]]
            e = _weighted_choice([e for e, _ in edges], [c * self.P[k - 1][e.src] for e, c in edges])
            prefix[k - 1] = tuple(sample_letter_from_BDD(e.cond, self.cache))
            cur = e.src
        cycle = []
        cur, flag = s, self.acc[s]
        for k in range(q, 0, -1):
            cands, ws = [], []
            for e, c in self.out[cur]:
                f2 = flag or self.acc[e.dst]
                w = c * self._completions(e.dst, s, k - 1, f2)
                if w:
                    cands.append((e, f2))
                    ws.append(w)
            e, flag = _weighted_choice(cands, ws)
            cycle.append(tuple(sample_letter_from_BDD(e.cond, self.cache)))
            cur = e.dst
        return prefix, cycle


# ---------------------------------------------------------------------------
# Sampling positive and negative lassos


def random_lasso(nap, length, min_cycle):
    q = random.randint(min_cycle, length)
    p = length - q
    prefix = [tuple(random.randint(0, 1) for _ in range(nap)) for _ in range(p)]
    cycle = [tuple(random.randint(0, 1) for _ in range(nap)) for _ in range(q)]
    return prefix, cycle


def _guided(formula, ap, number, length, min_cycle, exclude, check_aut, tries_factor=50):
    sampler = LassoSampler(formula, ap, length)
    shapes = [(length - q, q) for q in range(min_cycle, length + 1)]
    shapes = [sh for sh in shapes if sampler.weight(*sh) > 0]
    if not shapes:
        raise SamplingError(f"no lasso of length {length} for {formula}")
    found = []
    seen = set(exclude)
    for _ in range(tries_factor * number):
        if len(found) == number:
            return found
        shape = random.choice(shapes)
        prefix, cycle = sampler.sample(*shape)
        if not accepts(check_aut, prefix, cycle, ap):
            raise AssertionError("Spot membership check failed on a guided lasso")
        c = canonical(prefix, cycle)
        if c not in seen:
            seen.add(c)
            found.append((c, shape))
    raise SamplingError(f"guided sampling found {len(found)}/{number} lassos for {formula}")


def sample_pos_neg(formula: spot.formula, ap, nb_pos, nb_neg, length, min_cycle=1, budget_factor=100):
    """Distinct positive and negative lassos (canonical forms), drawn with shapes
    p + q = length. Returns two lists of (canonical lasso, shape, guided)."""
    aut = translate(formula, ap)
    naut = translate(spot.formula.Not(formula), ap)
    pos, neg = [], []
    seen = set()
    for _ in range(budget_factor * (nb_pos + nb_neg)):
        if len(pos) >= nb_pos and len(neg) >= nb_neg:
            break
        prefix, cycle = random_lasso(len(ap), length, min_cycle)
        shape = (len(prefix), len(cycle))
        c = canonical(prefix, cycle)
        if c in seen:
            continue
        if accepts(aut, *c, ap):
            if len(pos) < nb_pos:
                seen.add(c)
                pos.append((c, shape, False))
        elif len(neg) < nb_neg:
            seen.add(c)
            neg.append((c, shape, False))
    if len(pos) < nb_pos:
        pos += [(c, sh, True) for c, sh in _guided(formula, ap, nb_pos - len(pos), length, min_cycle, seen, aut)]
        seen |= {c for c, _, _ in pos}
    if len(neg) < nb_neg:
        neg += [(c, sh, True) for c, sh in _guided(spot.formula.Not(formula), ap, nb_neg - len(neg), length, min_cycle, seen, naut)]
    return pos, neg


# ---------------------------------------------------------------------------
# JSON encoding


def lasso_to_json(lasso, ap):
    prefix, cycle = lasso
    return {
        "prefix": {a: [v[i] for v in prefix] for i, a in enumerate(ap)},
        "cycle": {a: [v[i] for v in cycle] for i, a in enumerate(ap)},
    }


def lasso_from_json(t, ap):
    p = len(t["prefix"][ap[0]])
    q = len(t["cycle"][ap[0]])
    prefix = tuple(tuple(t["prefix"][a][i] for a in ap) for i in range(p))
    cycle = tuple(tuple(t["cycle"][a][i] for a in ap) for i in range(q))
    return prefix, cycle


# ---------------------------------------------------------------------------
# Trivial baseline: is the sample separated by a formula of size at most 3?


def trivial_separator(pos, neg, ap):
    """Returns a formula of size at most 3 among l, F l, G l, X l, GF l, FG l
    (l a literal) that separates the sample, or None."""

    def evals(lasso):
        prefix, cycle = lasso
        word = list(prefix) + list(cycle)
        res = {}
        for i, a in enumerate(ap):
            for neg_lit, name in ((False, a), (True, f"!{a}")):
                def lit(x):
                    return x[i] != neg_lit
                res[name] = lit(word[0])
                res[f"X {name}"] = lit(letter_at(prefix, cycle, 1))
                res[f"F {name}"] = any(lit(x) for x in word)
                res[f"G {name}"] = all(lit(x) for x in word)
                res[f"G F {name}"] = any(lit(x) for x in cycle)
                res[f"F G {name}"] = all(lit(x) for x in cycle)
        return res

    ep = [evals(t) for t in pos]
    en = [evals(t) for t in neg]
    for f in ep[0] if ep else en[0]:
        if all(e[f] for e in ep) and not any(e[f] for e in en):
            return f
    return None
