# Five-family memory policy search

Keep the word-BM25 baseline. Neither of the two challengers passed the validation reader-cost cap, and both lost 16.67 percentage points on LongMemEval abstention in confirmation. The result supports testing character-density retrieval for supported recall while improving abstention before promotion.

## Confirmation

Utilities are percentages. The score averages outcomes within each history/task first, then histories within each task, tasks within each family, and the five families equally. Robust utility puts 80% weight on this family macro and 20% on the weakest family. Every planned case remains in the denominator.

| Family | Baseline | Always use char-density | Use char-density when baseline packet fills 2 KiB |
|---|---:|---:|---:|
| LoCoMo | 54.50 | 58.11 | 58.11 |
| LongMemEval-S | 76.55 | 77.84 | 77.84 |
| BEAM 128K | 56.68 | 63.11 | 63.11 |
| MemoryAgentBench | 38.69 | 42.06 | 42.06 |
| Structured everyday tasks | 84.22 | 82.17 | 84.22 |
| Family macro | 62.13 | 64.66 | 65.07 |
| Weakest family | 38.69 | 42.06 | 42.06 |
| Robust utility | 57.44 | 60.14 | 60.47 |

The bounded missing-grade macro differences are +0.60 to +4.74 pp for always switching and +1.01 to +5.15 pp for the 2 KiB policy. These are worst/best missing-grade substitutions. Dependence across questions limits inference, especially for LoCoMo with two confirmation conversations and MemoryAgentBench with four source groups. Both challengers scored 75.0% on 12 LongMemEval abstention cases vs 91.67% under the baseline. The always-switch arm also introduced one additional false abstention and one additional stale/withdrawn output on the everyday action fixture. All 24 unknown action arguments were kept unknown under each arm.

| Confirmation serving measure | Baseline | Always char-density | 2 KiB char-density |
|---|---:|---:|---:|
| Settled reader USD across 532 requests | 0.076629 | 0.080015 | 0.079766 |
| Reader tokens | 565,383 | 580,358 | 580,352 |
| BEAM p50 / p95 reader-path ms | 1224 / 5845 | 1219 / 4837 | 1219 / 4837 |
| Everyday p50 / p95 reader-path ms | 707 / 3875 | 671 / 2199 | 707 / 3875 |

The latency entries are recorded per-request reader-path times with prebuilt rankings. A switched request in a deployment also computes the word-BM25 fill signal. The table excludes this incremental serving overhead and excludes grading cost. Full per-family timing and token counts are in the [confirmation receipt](confirmation.json).

## Search and decision

- One router serves all five families. It runs word BM25 with rank-order packing to observe eligible evidence bytes. It either uses that packet with the seed reader or switches to character ranking with density packing and one of three frozen reader prompts. There are 33 programs over the three readers and eleven fixed activation rules. Routing sees packet size only. It also uses one permitted scope and time view per request upstream of retrieval.
- GEPA 0.1.4, pinned SkyDiscover AdaEvolve and uniform random search each ran eight distinct evaluations including a common seed per run across three matched seeds. They visited 30 unique policies across all runs. GEPA and AdaEvolve used local proposals with no hosted optimizer calls. All nine training nominees reduced to two policies, both with the unchanged seed reader. The best training robust values were 56.50% in one seed and 56.33% in two seeds for each optimizer. Which seed found which result differed. All nine tied at 45.35% unconstrained robust utility on validation against 43.10% for baseline. No optimizer established lift over random search.
- The validation costs were $0.024632 for baseline, $0.028185 for the always-switch challenger, and $0.028143 for the threshold challenger. This breached the +10% settled reader cost cap. Other gates screened each family and each tracked abstention task at −5 pp, action safety errors, and completion. Confirmation was run for the frozen unique challengers and baseline.
- Confirmation used the earlier measured public reader outcomes and a new reader run on the independent synthetic action panel. The earlier study had already exposed public confirmation outcomes in its own reporting. The new search accessed only public train/development scores for optimization and selection. Public archive arm availability limits the tested architecture space. Synthetic action material measures structured decision utility on fictional timelines using scoped raw-source replay, without exercising native writer, consolidation, or product retrieval. The shared comparison does not establish product performance or justify a deployment.

| Family | Train cases / histories | Validation cases / histories | Confirmation cases / histories |
|---|---:|---:|---:|
| LoCoMo | 16 / 4 | 32 / 1 | 112 / 2 |
| LongMemEval-S | 16 / 16 | 32 / 31 | 112 / 110 |
| BEAM 128K | 16 / 8 | 32 / 2 | 112 / 8 |
| MemoryAgentBench | 16 / 4 | 32 / 2 | 112 / 4 |
| Structured everyday tasks | 90 / 10 | 108 / 12 | 84 / 12 |
| Total | 154 / 42 | 236 / 48 | 532 / 136 |

Across the three splits there were zero repeated case IDs or history IDs within each family. On the action panels the historical preprocessor initially used the task metadata to select the permitted historical view. The finalized replay uses request wording or an explicit caller flag. Recomputing every packet without task metadata reproduced all 960 packet hashes and byte lengths, under the same 4 KiB cap. The independently authored confirmation cases give stronger transfer evidence than the generated train and development fixtures, which share workflow templates. [Packet audit](packet-audit.json)

The 960 completed new synthetic action reader calls cost $0.022226. A recovery attempt settled $0.000202 across its charged receipts. The initial sandbox-denied networking attempt settled $0 and retained $0.630990 of reservations in the central ledger. No public inputs were resent. [Acquisition reconciliation](acquisition-cost.json)

## Reproduce

From the benchmark root, with the archived public requests and central receipt ledger available locally, run discovery and confirmation offline. Use a fresh output directory and matching archive/run arguments for a new panel.

~~~powershell
.venv/Scripts/python.exe -B -m gluomem_bench.optimization.unified_search search
.venv/Scripts/python.exe -B -m gluomem_bench.optimization.unified_search confirm
~~~

[Search and validation receipt](search-results.json), [frozen selection](freeze.json), [confirmation receipt](confirmation.json)


The [V2 scoring sensitivity](score-v2-sensitivity/README.md) corrects two provable schema-key false positives and retains the same decision. This document preserves the original V1 results.

The follow-up [adaptive confidence and disagreement search](adaptive/README.md) tested broader pre-answer routing rules. No frozen nominee passed both validation and exploratory confirmation.
