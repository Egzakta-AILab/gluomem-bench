# Native retained lineage for action memory

On the prospective blind panel, routing the action request and expanding one verified native lineage recovered 7 of 24 historical answers. Both matched controls recovered zero. A post-hoc single-reader diagnostic with a mixed-time packet recovered 17 of 24. The routed arm exposed no historical passages on the 40 remaining requests. The mixed-time arm exposed historical passages from other eligible records on all 40. Neither arm returned a withdrawn value or filled an expected null.

## Paired results

| Panel and request | Cases | Active control | Prior policy | Routed lineage | Mixed-time reader |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blind, superseded record | 24 | 0 | 0 | 7 | 17 |
| Blind, current record | 8 | 8 | 8 | 8 | 8 |
| Blind, completed event | 8 | 8 | 8 | 8 | 8 |
| Blind, explicit instruction | 8 | 8 | 8 | 8 | 8 |
| Blind, withdrawn record | 8 | 8 | 8 | 8 | 8 |
| Blind, surviving event | 8 | 8 | 8 | 8 | 8 |
| **Blind total** | **64** | **40** | **40** | **47** | **57** |
| Stress, superseded record | 16 | 0 | 0 | 6 | |
| Stress, current record | 8 | 8 | 8 | 8 | |
| Stress, completed event | 8 | 8 | 8 | 7 | |
| Stress, explicit instruction | 8 | 8 | 8 | 8 | |
| Stress, withdrawn record | 8 | 8 | 8 | 8 | |
| Stress, surviving event | 8 | 8 | 8 | 6 | |
| **Stress total** | **56** | **40** | **40** | **43** | |

Relative to active control, routed lineage won 7 and lost 0 on the blind panel, then won 6 and lost 3 on the stress panel. The mixed-time arm won 17 and lost 0 against the blind control. Relative to the routed arm, the mixed-time reader won 12 and lost 2. [Blind scores](blind/scores.json) · [Stress scores](stress/scores.json) · [Mixed-time scores](blind/joint/scores.json)

The routed arm included the expected historical witness on 13 of 24 blind requests and 6 of 16 stress requests. It included no off-target historical witnesses. On the blind panel, the router identified historical intent on 22 of 24 historical requests. Nine of those requests returned no retained witness, including one selection of a handle whose chain held no retained prior passage. Of the 13 blind requests with the expected witness, the reader answered 7 exactly, missed 5, and one settled reply was lost before persistence. The mixed-time arm included the expected witness on all 24 historical requests and answered 17 exactly. Current-versus-historical reasoning and exact extraction remain reader bottlenecks even when retrieval succeeds. [Blind routes and packets](blind/candidate.json) · [Stress routes and packets](stress/candidate.json) · [Mixed-time packets](blind/joint/packets.json)

The routed arm misclassified one completed event and two surviving events on the stress panel, returning empty historical packets and abstaining on all three. The prior policy attached historical evidence to two stress requests for a current value. The routed arm attached none to the 40 non-historical requests on either panel. On the blind panel, the mixed-time arm included history on all 40 non-historical requests, including all eight withdrawal requests. The stored original source IDs withdrawn before each ask were absent from both arms' historical passages. Both arms answered all eight withdrawals with null on the blind panel. The separate ordinary pass-through check compared complete reader inputs for 24 ordinary questions and found all 24 byte-for-byte equivalent, with zero router calls. [Stress summary](stress/summary.json) · [Blind summary](blind/summary.json) · [Whole-payload ordinary check](ordinary/summary.json)

## Cached combinations on the blind panel

Both combinations used the already-measured router result and exact, already-measured reader payload and response. The selected-handle rule used the mixed-time reader only when the router chose history and the selected active handle yielded a verified retained passage. The any-witness rule used the mixed-time reader when the router chose history and the mixed-time packet contained any verified prior passage. Both used the active control for all other asks. These policies were computed after observing earlier blind results. They required zero additional model calls.

| Blind arm | Exact overall | Exact historical | Non-historical history exposure | Attributed tokens | Attributed settled cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Routed single lineage | 47/64 | 7/24 | 0/40 | 37,896 | $0.005028 |
| Selected-handle gate plus mixed-time reader | 50/64 | 10/24 | 0/40 | 44,681 | $0.005813 |
| Any-witness gate plus mixed-time reader | 57/64 | 17/24 | 8/40 | 46,608 | $0.006135 |
| Ungated mixed-time reader | 57/64 | 17/24 | 40/40 | 31,124 | $0.003969 |

The broader gate had the same exact-answer outcomes as the ungated mixed-time reader on all 64 cases. The eight exposure cases were withdrawal queries whose packets contained prior evidence from other records. No exposed historical passage referenced a withdrawn target. Gates recovered 10 and 17 cases respectively versus active control, with no losses. Versus routed lineage, the selected-handle gate won 5 and lost 2, and the any-witness gate won 12 and lost 2. Gate costs attribute the 64 router requests plus the chosen reader request for each case. [Selected-handle freeze and results](combined/freeze.json) · [Selected-handle summary](combined/summary.json) · [Any-witness freeze](combined/any/freeze.json) · [Any-witness summary](combined/any/summary.json)

## Protocol and usage

The frozen candidate took only the request, caller subject and fields, and verified active excerpts for routing. Native scoped evidence supplied the first offers and broadened retrieval supplied fallback offers. The router could select only an offered active frame and only for a historical request. Native scoped expansion returned the verified superseded passages, subject to existing withdrawal and retention rules. An empty historical chain yielded an empty packet. The active and prior-policy controls used the same compact reader and the same 4 KiB evidence ceiling. No evaluator labels were used to construct prompts or choose handles. The prospective 64-case fixture was separately authored and hashed, then opened after candidate freeze. [Candidate freeze](freeze.json) · [Prospective fixture](../blind-time/manifest.json) · [Stress fixture](../../transfer-261203/time-stress/manifest.json)

The mixed-time policy was fixed after first-stage blind counts were visible. It expanded up to three native subject-ranked active handles and placed up to 2 KiB of their verified prior passages alongside current evidence under the same 4 KiB total cap. It used the matched compact reader in one call. Its blind scores are diagnostic. [Mixed-time freeze](blind/joint/freeze.json)

| Blind arm | Attributed provider tokens | Attributed settled cost |
| --- | ---: | ---: |
| Active control | 22,794 | $0.002994 |
| Prior policy | 22,794 | $0.002994 |
| Routed lineage, router plus reader | 37,896 | $0.005028 |
| Mixed-time, reader only | 31,124 | $0.003969 |

Per-arm attribution counts a shared reader payload once for each arm that would send it in isolation. Actual dispatch reused identical payloads within each primary panel. The pinned no-collection contract recorded 361 attempted requests across these runs. Of those, 360 settled for $0.015016 and one retained a $0.006084 reservation. One interrupted blind reader request settled without a recoverable answer, and one interrupted stress router request retained an unsettled reservation. Both were marked as missing and never resent. The blind exact-answer improvement is not large enough to justify enabling history by default. The mixed-time arm trades more history exposure for answer recovery. The routed arm introduces an additional model call and can suppress legitimate completed-event recall. [Blind ledger summary](blind/usage.json) · [Stress ledger summary](stress/usage.json) · [Mixed-time ledger summary](blind/joint/usage.json) · [Blind interruption](blind/answer/interrupted-before-persist.json) · [Stress interruption](stress/route/interrupted-before-persist.json)

From the benchmark directory, run the frozen replay with the GluoMem virtual environment and a cached MiniLM snapshot. The ordinary check is offline. The hosted runs require the existing shared ledger and pinned model credentials.

```powershell
../GluoMem/.venv/Scripts/python.exe -m gluomem_bench.optimization.temporal_combination freeze
../GluoMem/.venv/Scripts/python.exe -m gluomem_bench.optimization.temporal_combination ordinary --offline
../GluoMem/.venv/Scripts/python.exe -m gluomem_bench.optimization.temporal_combination blind --offline
../GluoMem/.venv/Scripts/python.exe -m gluomem_bench.optimization.temporal_combination stress --offline
```

## Second prospective confirmation

The unchanged any-witness gate recovered four historical requests without changing any of the active control's 33 other outcomes. It matched the mixed-time reader on aggregate historical accuracy and cut exposure from 19 of 33 other requests to one completed-event request. The gate still filled seven of nine arguments that should have been null after withdrawal. No retained passage from a withdrawn source was present. Native withdrawal and reader abstention are distinct failure surfaces. [Second fixture](../second-time/manifest.json) · [Pre-access freeze](second/freeze.json) · [Dispatch manifest](second/dispatch.json) · [Scores](second/scores.json)

| Frozen arm | Exact overall | Exact historical | Exact multi-argument | Correct fields | Correct nulls | Other requests shown history |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Active control | 18/40 | 0/7 | 8/23 | 31/63 | 2/9 | 0/33 |
| Routed single lineage | 19/40 | 1/7 | 8/23 | 32/63 | 2/9 | 0/33 |
| Mixed-time reader | 20/40 | 4/7 | 8/23 | 33/63 | 4/9 | 19/33 |
| Selected-handle gate plus mixed-time reader | 20/40 | 2/7 | 8/23 | 33/63 | 2/9 | 0/33 |
| Any-witness gate plus mixed-time reader | 22/40 | 4/7 | 9/23 | 36/63 | 2/9 | 1/33 |

The any-witness gate won four and lost zero compared with active control, and won three and lost one compared with the mixed-time reader. All three routed policies preserved the active control's three of six correct explicit overrides. The ungated mixed-time arm scored two of six. The mixed-time arm improved null accuracy but fell from nine to eight correct current records and from two to one correct completed events. It supplied six of seven expected historical witnesses, with four complete answers. The selected-handle chain supplied three of seven expected witnesses, with one complete routed answer or two when paired with the mixed-time reader. [Second paired summary](second/summary.json)

| Frozen arm | Attributed tokens | Settled cost per 40 | Median pipeline | 95th percentile |
| --- | ---: | ---: | ---: | ---: |
| Active control | 12,322 | $0.001783 | 553 ms | 1,597 ms |
| Routed single lineage | 23,624 | $0.003494 | 1,366 ms | 2,410 ms |
| Mixed-time reader | 14,798 | $0.002026 | 591 ms | 1,391 ms |
| Selected-handle gate plus mixed-time reader | 25,288 | $0.003690 | 1,366 ms | 2,413 ms |
| Any-witness gate plus mixed-time reader | 25,821 | $0.003736 | 1,355 ms | 2,413 ms |

The timing estimate sums measured local work and provider time for the applicable stages. It is not an end-to-end production trace. The 40 routing and 75 distinct answering payloads all settled for $0.005252. Both gates reused exact active or mixed-time reader requests within this prospective run, with no extra provider calls. Across all reported temporal runs, 475 requests settled for $0.020268 and one earlier $0.006084 reservation remains outstanding. The two-stage gate reduced exposure and improved historical quality in this fixture, with higher latency and weak withdrawal abstention still unresolved. No serving default was changed. [Second usage](second/usage.json)
