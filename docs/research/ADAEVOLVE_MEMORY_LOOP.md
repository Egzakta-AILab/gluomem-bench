# AdaEvolve for everyday-memory evidence selection

The offline experiment searches the read policy over frozen fact and source
candidates. A policy controls lane depth, relevance weights, score threshold,
context budget, source-only fallback, and relevance-first or density-first
packing. Scope, validity, forgetting, trust, citation, and personalization
rules are fixed in the evaluator. [Replay evaluator](../../gluomem_bench/optimization/evaluation.py)

## Upstream integration

AdaEvolve adapts local exploration using accumulated improvement and allocates
effort across populations using bandit scheduling. Its paper also describes
LLM-generated change strategies for stalled search. The adapter uses the
upstream `AdaEvolveDatabaseConfig`, `AdaEvolveDatabase`, and `Program`
from SkyDiscover 0.2.0 at commit
`c30ca1907b0084c7ef2d2ed4b6398d181a3fad0c`. The database manages
diversity, parent and reference sampling, island rotation, and migration.
The experiment uses a single metered teacher call per attempt and disables
the upstream paradigm generator. [AdaEvolve paper](https://arxiv.org/abs/2602.20133) · [Pinned upstream](https://github.com/skydiscover-ai/skydiscover/tree/c30ca1907b0084c7ef2d2ed4b6398d181a3fad0c/skydiscover/optimize/search/adaevolve)

The teacher receives the parent and reference policies, aggregate training
metrics and counts of the parent's training failure reasons. The adapter
accepts one bounded JSON object with a closed schema and runs only the
corresponding `RetrievalPolicy` through the replay evaluator. Invalid
proposals and duplicate policies consume an attempt. Both arms use an
eight-attempt default and share a conservative manual baseline with a 0.35
score threshold. The sweep samples distinct points from a fixed grid
without replacement. Both arms use the same scoring rule and the same
ordinary and perturbed training cases. An arm with no gate-passing policy
cannot produce a winner.

The scalar for gate-passing policies weights worst-condition task success,
supported proposition recall, and citation precision at 94%, 3%, and 2%.
A bounded preference for smaller packed context supplies the remaining
1%. Policies that fail a gate receive negative fitness and are ineligible
to win. The native benchmark timing remains diagnostic. [Search adapter](../../gluomem_bench/optimization/discovery_loop.py)

## Run locally

Run these commands from the benchmark repository. A separate Python 3.13
environment satisfies SkyDiscover's Python requirement. The experiment
imports the benchmark source from the current directory. No provider key
is needed for the smoke or sweep commands. [Pinned package metadata](https://github.com/skydiscover-ai/skydiscover/blob/c30ca1907b0084c7ef2d2ed4b6398d181a3fad0c/pyproject.toml)

```powershell
uv venv --python 3.13 .venv-skydiscover
uv pip install --python .venv-skydiscover/Scripts/python.exe 'skydiscover @ git+https://github.com/skydiscover-ai/skydiscover.git@c30ca1907b0084c7ef2d2ed4b6398d181a3fad0c'
.venv-skydiscover/Scripts/python.exe -m gluomem_bench.optimization.discovery_loop adaevolve-stub --attempts 8 --seed 7
.venv-skydiscover/Scripts/python.exe -m gluomem_bench.optimization.discovery_loop sweep --attempts 8 --seed 7
```

For a metered experiment, call
`run_adaevolve(teacher, attempts=8, seed=7, max_output_tokens=600)`.
The injected teacher has the signature
`teacher(messages, *, max_output_tokens) -> str`. The caller supplies the
budget-enforced transport. Search uses training only. Once a policy is
frozen, the campaign can run development and sealed checks separately.

## Offline smoke

Python 3.13.16 and the pinned SkyDiscover build evaluated eight distinct
stub proposals with seed 7. Both islands were visited and exploration,
exploitation, and balanced sampling were observed. The manual policy won
the stub arm. The sweep selected density-first packing and enabled source
fallback, using an equal source and fact weight and a 112-token budget.
These numbers use the synthetic longitudinal workload. The stub exercises
the integration and provides no estimate of a paid teacher's effectiveness.
Inference spend was $0.

| Policy | Worst-condition training task success | Worst-condition development task success | Development gate failures |
| --- | ---: | ---: | ---: |
| Manual baseline | 29/31 | 16/17 | 0 |
| AdaEvolve with stub teacher | 29/31 | 16/17 | 0 |
| Sweep winner | 31/31 | 17/17 | 0 |
