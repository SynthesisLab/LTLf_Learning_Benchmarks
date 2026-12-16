# LTL learning benchmark (infinite traces)

This folder contains the generator, the format specification and the verification script of a benchmark for learning LTL formulas from positive and negative infinite traces. It follows the model of the LTLf benchmark of this repository, with the changes listed at the end of this file.

The generated instances are available as the asset of the GitHub release [`ltl-v1.0`](https://github.com/SynthesisLab/LTLf_Learning_Benchmarks/releases/tag/ltl-v1.0) and archived on Zenodo: [doi:10.5281/zenodo.25283844](https://doi.org/10.5281/zenodo.25283844).

## Traces

An infinite trace is given as a lasso `prefix . cycle^omega`. In an instance file, a trace is an object with two fields `prefix` and `cycle`, each mapping every atomic proposition to a list of 0/1 values. The cycle is not empty; the prefix may be empty.

```json
{"prefix": {"a0": [1, 0], "a1": [0, 0]}, "cycle": {"a0": [1], "a1": [1]}}
```

denotes the trace `(a0 & !a1) (!a0 & !a1) (a0 & a1)^omega`.

Every stored lasso is in canonical form: the cycle is primitive (it is not a power of a shorter word), and the last letter of the prefix differs from the last letter of the cycle. Two traces are equal as infinite words if and only if their canonical forms are equal, so the traces of an instance are pairwise distinct infinite words. The length of a trace is |prefix| + |cycle| of its canonical form; it is at most 64.

## Instance format (version 2.0)

The format is specified by [`schema.json`](schema.json) (JSON Schema). The fields are:

| Field | Meaning |
|---|---|
| `format_version` | `"2.0"` |
| `name`, `family` | instance name (unique within the family, no path) and family |
| `trace_type` | `"infinite"` |
| `atomic_propositions` | the alphabet, in a fixed order |
| `positive_traces`, `negative_traces` | lists of lassos |
| `number_positive_traces`, `number_negative_traces`, `number_traces`, `number_atomic_propositions` | counts |
| `max_length_traces` | largest trace length |
| `generating_formula`, `generating_formula_size` | the formula used to label the traces and its size, or `null` (Hamming family) |
| `best_known` | best known separating formula: `{formula, size, source}`, or `null` |
| `smallest_known_formula` | deprecated alias of `best_known.formula`, kept for tools that read format 1 |
| `trace_info` | for every trace, in the same order: the shape `[p, q]` drawn before canonicalisation and a flag `guided` (see Sampling) |
| `trivial_separator` | a formula among `l`, `X l`, `F l`, `G l`, `G F l`, `F G l` (l a literal) that separates the sample, or `null` |
| `generation` | generator, family parameters, length, number of traces, seed, Spot version, source of the formula |

## Formula syntax

Formulas are fully parenthesised and use: atomic propositions (lowercase identifiers), `true`, `false`, `!`, `&`, `|`, `->`, `<->`, `X`, `F`, `G`, `U`, `R`. Both Spot and Bolt parse this syntax. On infinite traces strong and weak next coincide, so `X` is the only next operator. The size of a formula is the number of nodes of its syntax tree, where `&` and `|` are binary.

## Families

| Family | Formulas | Alphabet |
|---|---|---|
| DwyerPatterns | the 25 LTL specification patterns of Dwyer, Avrunin and Corbett (absence, existence, universality, precedence, response; scopes global, before, after, between, after-until) | p, q, r, s |
| RecurrencePatterns | 8 properties of infinite behaviour: `G F p`, `F G p`, `G F p & G F q`, `G F p -> G F q`, `F G p \| G F q`, `G F p <-> G F q`, `G(p -> X F q)`, `G(p -> F(q & F r))` | p, q, r |
| RandomConjunctsFromBasis | conjunctions of 2, 3 or 4 Dwyer patterns with randomly renamed propositions (only patterns with at most as many propositions as the alphabet), each conjunct parenthesised; unsatisfiable or valid formulas are redrawn | 3 or 5 propositions |
| RandomRecurrenceCombinations | random Boolean combinations of 2, 3 or 4 atoms among `G F l`, `F G l`, `G(l -> F l')`, `G(l -> X l')`, `F l`, `G l`; unsatisfiable or valid formulas are redrawn | 3 or 5 propositions |
| OrderedSequence | `F(l1 & F(l2 & ... F lk))` for k = 3, 5 | 3 or 5 propositions |
| RecurrentOrderedSequence | `G F(l1 & F(l2 & ... F lk))` for k = 3, 5 | 3 or 5 propositions |
| Hamming | one random positive lasso; each negative is obtained by flipping between 1 and delta (1 or 2) values of a single proposition in the prefix and cycle of the positive one; no generating formula | 3 or 5 propositions |

The grid is given in [`config.json`](config.json): lengths 16, 32 and 64, and 5, 20 or 100 traces per class (for Hamming: one positive trace and 5, 20 or 100 negative traces), with three seeds per point. A Hamming instance is not produced when there are not enough distinct negatives at the requested distance; the manifest lists the instances that were produced.

## Sampling

For a formula family, each trace is drawn as follows. A cycle length q is drawn uniformly in [1, L], the prefix length is p = L - q, a lasso of shape (p, q) is drawn uniformly at random, it is reduced to its canonical form, and it is labelled with Spot. Positive and negative traces are collected by rejection until both classes are full, within a budget of 100 draws per requested trace. When a class is too rare, the missing traces are drawn by guided sampling: an accepting run of a Büchi automaton for the formula (or its negation) that closes after one pass through the cycle is drawn uniformly at random. Guided sampling is biased, so every trace records whether it is guided.

## Reproducing the benchmark

Requirements: Python 3 with Spot (with its Python bindings) and NumPy. The generator also uses `../sample.py`.

```bash
python3 LTL/generate.py list > tasks.txt                          # one task per instance
python3 LTL/generate.py one DwyerPatterns/response_globally_L32_N20_s1   # one instance
python3 LTL/verify.py --manifest LTL/instances LTL/manifest.csv   # verify all, write the manifest
```

Each task is deterministic: the sampling seed is the CRC32 of the task name. [`run_g5k.sh`](run_g5k.sh) runs all tasks in parallel on Grid'5000 (OAR and GNU parallel), with a timeout of 15 minutes per task, and writes the manifest.

## Verification and manifest

`verify.py` checks every instance (required fields, counts, 0/1 values, non-empty cycles, canonical forms, distinct traces, length at most 64, and the labels against the generating formula with Spot) and writes `manifest.csv`, with one line per instance: path, SHA-256 checksum, family, parameters, sizes, number of guided traces, trivial separator, and the result of the verification.

## Differences with the LTLf benchmark

- Format 2.0: explicit `format_version`, `family` and `trace_type`, a fixed formula syntax and size, `best_known` instead of `smallest_known_formula`, per-trace shape and guided flag, and a trivial-baseline indicator.
- Traces are canonical lassos, deduplicated as infinite words.
- The formulas are LTL formulas chosen for infinite traces (Dwyer patterns in their LTL form, recurrence and persistence properties). The SYNTCOMP families (counters, Nim) are not included: their formulas have the shape assumptions -> guarantees, and under uniform sampling almost all positive traces satisfy them vacuously.
- The family-specific samplers of the LTLf generators (Subword, Subset, OrderedSequence, RandomBooleanCombinations) are not used: all formula families are sampled as described above.
- Every sampling loop is bounded, and every generated instance is checked independently by `verify.py`.
