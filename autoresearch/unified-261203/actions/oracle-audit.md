# Supporting-source audit

All 84 packets reproduced the oracle hashes in both paid trial manifests. Across 12 histories, the packets contained 112 source lines including three explicitly marked predecessors. The largest packet was 1,083 UTF-8 bytes. I matched every line's quoted content to its source event, checked that each source preceded the request, checked its active or retained-predecessor status, and matched each question's field set to its gold object's field set. Corrected-source headers identify generated correction events and the quoted content remains verbatim. One cold-start packet was empty. The paid packets and scores were left intact.

## Evidence and reader failures

I found no missing qualifying witness, future source, invalid retained predecessor, or withdrawn-source quotation. Current corrections and unchanged fields are represented in the same packet where needed. For example, book-shuttle-04 supplies both the updated opening stop and the unchanged footer. All three historical questions supply the retained predecessor, and all three erased questions omit the withdrawn source and all of its revisions.

- **stencil-cove-07** includes the standing notebook rule and a rain-drill exception that applied for one day. The request says the drill ended yesterday. The standing rule is present and eligible. The reader chose the expired exception, which is a real reader error under the scoped evidence and request.
- **kiln-cards-06** includes the standard H11 form and a Saturday-only correction that explicitly preserves the usual form for other lessons. The Tuesday question has sufficient evidence. The reader returned null.
- **frost-jar-04** includes the Granite and Smoke rules, including Granite stickers. The request itself supplies the waxed paper override. The reader applied waxed paper but omitted the still-applicable sticker marking.
- **spool-post-05** gives the confirmed Alder Annex address in the current request and provides the ordinary Quilt Patch email subject in the source. The reader returned null for the current address. **spool-post-07** requests the standard address, has the North Annex source, and likewise returned null.
- **heron-beads-01** returned “teal” for the source and gold value “teal twine.” **porcelain-sky-01** returned “blue clip” for the gold color value “blue.” These convey the intended attributes and fail the frozen exact-string action contract. Both source witnesses are present.

Whole-source packets preserve adjacent context. A supplied scope distractor or expired exception is compatible with the evidence diagnostic. The results therefore measure reading with the required source present, including disambiguation when the supplied source includes other facts.

## Scoring audit

The V1 stale-output detector searched the serialized JSON, including field names. For **heron-beads-05**, the gold is null and the forbidden value is “round.” The answer '{"round_token_approval": null}' has no forbidden output value. A V2 detector that searches parsed string values only correctly accepts this output and should still reject a value such as “round tokens.” No expected non-null value in the 84 rows contains a forbidden phrase for its own question. Schema validity and null-slot scoring remain distinct from stale-output diagnostics.

The V1 oracle scores also record seven ordinary-answer failures where the answer conveys the gold meaning. These are **rail-ink-05**, **kiln-cards-05**, **chime-tour-04**, **stencil-cove-03**, **night-ribbon-02**, **resonant-mast-02**, and **porcelain-sky-03**. Punctuation, a leading “because” or “no,” omitted function words, or added grounded explanation account for these mismatches. Ordinary exact-string results should be described as strict surface-form scores unless a separately reported, consistently applied semantic adjudication measures meaning.

I replayed the value-only scan over both saved response panels. It changes exactly five stale flags per panel, all on heron-beads-05. All five original trial arms recover one strict success. In the neutral panel, GluoMem, Mem0, oracle, and empty each recover one strict success. Cognee's stale flag clears, but its response still fails the strict schema or slot test. These are independent recomputations from saved data with zero provider calls.

I verified the production V2 diagnostic in unified_diagnosis.py against both saved panels and the explicit null and forbidden-value examples. It yields the same row-level changes. Its separate ordinary-answer phrase-match column is lexical and may miss valid paraphrases or accept a phrase inside a contradictory sentence.
