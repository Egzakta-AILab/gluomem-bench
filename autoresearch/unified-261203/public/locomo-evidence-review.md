# LoCoMo native packet evidence review

I reviewed the complete 4,096-byte-capped text available to the shared reader for each of the eight frozen LoCoMo questions and each of the three native systems. I compared each packet with the question, reference, official annotated turns, and nearby source context where needed. I accepted faithful paraphrase and support assembled across packet entries. I used the existing binary grades to mark answers as passed or failed. The grade and the evidence judgment measure different things.

**Sufficient** means the packet supports the reference at the requested level of detail, allowing ordinary inference. **Partial** means it carries a relevant part of the support, offers a weaker inference, or omits a material qualifier. **Absent** means it supplies no answer-bearing evidence. **Indeterminate** means the supplied benchmark modality does not let me verify the reference-specific clue. This is one reviewer’s judgment on one conversation.

| Case | GluoMem | Mem0 | Cognee | Evidence judgment |
|---|---|---|---|---|
| u001 | Partial · failed | Sufficient · passed | Sufficient · passed | GluoMem retrieved one annotated turn with an indirect cue. Mem0 preserved the decisive appraisal in paraphrase. Cognee retrieved direct source wording outside the annotated set. |
| u002 | Indeterminate · failed | Indeterminate · failed | Indeterminate · failed | No packet provides a geographic identifier. The official annotated turn points to a map, but the available text contains only a generic image description. The intended location clue cannot be checked from that description. |
| u003 | Partial · failed | Sufficient · passed | Sufficient · passed | The annotated turn establishes the donation without identifying the recipient. GluoMem reproduced that gap. Mem0 joined paraphrased facts across entries. Cognee retrieved the annotated turn and the identifying follow-up. |
| u004 | Absent · failed | Partial · failed | Sufficient · passed | GluoMem lacked a usable ownership chronology. Mem0 provided indirect and inconsistent ownership cues. Cognee included a dated later acquisition and identification of the pre-existing pet. The cutoff inference is reasonable, though the packet does not independently rule out every other pet at that date. |
| u005 | Partial · failed | Partial · passed | Absent · failed | GluoMem showed a search and practical advice from both participants without establishing shared frustration. Mem0 captured a joint conversation about finding suitable places, but the shared sentiment was implicit. Cognee retrieved adjacent pet themes without support for the specific difficulty. |
| u006 | Partial · failed | Partial · failed | Absent · failed | GluoMem returned an unnamed visit. Mem0 also preserved the generic trail-map clue in paraphrase. Neither supplies a unique identification, and the official text captions do not establish it. Cognee retrieved scenery and outings without linking them to the designated visit or map. |
| u007 | Sufficient · passed | Sufficient · passed | Sufficient · passed | GluoMem and Cognee retained the relevant annotated turn. Mem0 preserved its full meaning in a concise paraphrase. |
| u008 | Absent · failed | Partial · passed | Partial · passed | GluoMem retrieved an unrelated episode. Mem0 preserved the event and an approximate time. Cognee preserved the official relative date and neighboring dated turns. The narrow reference window still depends on how the relative date and conversational sequence are interpreted. |

| System | Sufficient | Partial | Absent | Indeterminate | Reader passes |
|---|---:|---:|---:|---:|---:|
| GluoMem | 1 | 4 | 2 | 1 | 1/8 |
| Mem0 | 3 | 4 | 0 | 1 | 5/8 |
| Cognee | 4 | 1 | 2 | 1 | 5/8 |

Every packet I marked sufficient passed. Three passes came from packets with partial support across Mem0 and Cognee. Those grades do not establish whether the reader made a sound inference, supplied missing detail independently, or received credit for an approximate answer. The archived grading records contain the score and an answer hash.

The annotation-only control passed five of eight. In u003 it missed the identifying follow-up that two native packets retrieved. Both geographic items failed in all three native arms and in the annotation-only control. The date cases are sensitive to the threshold for temporal inference. A stricter cutoff rule would move Cognee's u004 to partial. A broader tolerance for relative dates could move Cognee's u008 to sufficient.
