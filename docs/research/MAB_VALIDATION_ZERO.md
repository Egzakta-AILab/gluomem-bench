# Why Banking77 and DetectiveQA scored zero on validation

**Banking77 was a demonstrated prompt–scorer mismatch.** Across six distinct validation arms, all 96 completed answers matched the SHA-256 of the prompt-requested lowercase form `label: N`. In **90 of 96 cases**, N was the correct reference number. Each arm got 15 of 16 reference numbers right and one wrong. The pinned native scorer assigned all 96 zero exact match because the references are bare numbers and its extraction handles an `Answer:` prefix while preserving a `label:` prefix. This explains the false zero for those 90 answers. It does not establish that a particular evidence packet caused a correct classification, and the primary scores remain frozen.

**DetectiveQA has a format conflict but its observed zero is unresolved.** The pinned template asks for strict formatting and each validation question demonstrates a JSON object with an answer and reasoning. Native exact match accepts the literal letter-and-choice reference and rejects the demonstrated format even when the answer field is correct. None of the 96 answer hashes identified a tested exact output form. An arbitrary reasoning string makes the hash uninformative about answer content. The observed zeros could reflect format, wrong choices, insufficient evidence, or a combination. [Pinned upstream templates](https://github.com/HUST-AI-HYZ/MemoryAgentBench/blob/538026089d1a8a8eff05121d0db89b388f360eba/utils/templates.py) · [Pinned upstream scorer](https://github.com/HUST-AI-HYZ/MemoryAgentBench/blob/538026089d1a8a8eff05121d0db89b388f360eba/utils/eval_other_utils.py)

## Native scorer controls

| Deterministic prediction passed to the pinned scorer | Banking77 passed / 16 | DetectiveQA passed / 16 |
|---|---:|---:|
| Verbatim reference | 16 | 16 |
| Verbatim reference with `Answer:` prefix | 16 | 16 |
| Verbatim reference followed by explanation on another line | 16 | 16 |
| Verbatim reference followed by explanation on the same line | 0 | 0 |
| Requested `label: N` form with correct number | 0 | — |
| Correct choice in JSON with a reasoning field | — | 0 |
| Letter alone | — | 0 |
| Choice text without letter | — | 3 |
| Unrelated negative control | 0 | 0 |

The positive controls rule out a globally broken scorer or missing validation references. The Banking probe enumerated labels observed in the official history plus the reference label, hashed bounded exact output forms, and compared those hashes to saved answer receipts. The published report retains aggregate matches and no reconstructed answer strings. Detective probes test compatibility of the explicit format but cannot recover unrestricted text from hashes.

## What packets contained

Every one of the 192 distinct validation receipts matched the replayed packet's SHA-256 and byte count. Each task has 16 questions and six distinct validation configurations, counting the reader-only ablation once. The rank-only ablation reuses an existing configuration. All answers were recorded as scored, with no judge calls.

- **Banking77.** The full source has examples for all 77 numeric labels. The 4 KiB packets retained an average of about 52–54 complete verbatim utterance-and-label pairs and 37.5–38.3 distinct labels. A demonstration with the correct numeric label appeared for 15 of 16 baseline and manual requests and all 16 character-policy requests. A matching label from an example indicates label availability, and by itself does not establish that the example is semantically appropriate.
- **DetectiveQA.** All 16 references are letter-and-choice text and each correct choice text is already present among the target prompt's options. The book histories contained the literal normalized choice body for 4 of 16 questions. The baseline and manual packets retained it for 1 of 16, and the character-policy packets for 0 of 16. The validation rows have no annotated supporting turns. Literal option text is a weak proxy for the plot evidence needed to choose it, so these counts cannot establish retrieval sufficiency or its causal role in the zeros.

## Reproduction

The replay reads only validation answers from the existing trial ledger and uses no model API. Run the [replay script](./mab-validation-zero.py) in the benchmark environment with a --data-dir for each pinned corpus root, --mab pointing to the pinned native MAB snapshot, --live pointing to the original outcome receipts, and --out for the [aggregate receipt](./mab-validation-zero-results.json). The snapshot's isolated scorer environment supplies the native objective dependencies when available.

The same script exposes a separate numeric ICL diagnostic with --icl-source, --phase, --mab, --live, and --out. It checks the pinned template, runs the native format controls, and matches observed answer hashes against source label forms without altering primary scores. Confirmation mode requires the complete campaign result and must be requested explicitly.
