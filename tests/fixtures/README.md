# Authored selector fixtures

These are synthetic questions and answer keys authored for pipeline testing,
not generated run data. Keep questions and labels in separate files. The label
file is read only after diagnostic predictions have been sealed. Diagnostic
runs are permanently excluded from training export.

The three exact answers can be checked without a model:

- Exactly one red counter: `4 * 3 / choose(7, 2) = 4/7`.
- Nonnegative solutions of `2*x + 3*y = 17`: `(7,1), (4,3), (1,5)`.
- Recurrence values: `2, 5, 11, 23, 47, 95`.

This tiny public bank tests plumbing and obvious failures. It is not a sealed
benchmark, an estimate of general reasoning ability or a qualification suite
for promotion. Do not use it as training data or tune selection thresholds to
its results.

`approval-questions.jsonl` contains separately authored, unlabelled examples for
the opt-in approval policy. It supplies no accuracy oracle and is excluded from
training discovery when configured as `evaluation.approval_questions`.

`engineering-selector-questions.jsonl` and its separate answer key add six
authored circuit/mechanics checks for the selected pilot area. Exact arithmetic
tests independently verify Ohm's law, series/parallel currents, net force,
perpendicular torque and work. These diagnostic questions remain separate from
training discovery and do not establish general selector accuracy.
