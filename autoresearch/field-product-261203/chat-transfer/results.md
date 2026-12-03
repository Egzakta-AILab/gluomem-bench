# Everyday chat transfer results

| Arm | Exact actions | Known ordinary answers | Unrelated answers | All | Recall p50 | Mean packet | Reader cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native incumbent | 16/20 | 3/4 | 4/4 | 23/28 | 16.20 ms | 1,609 B | $0.002047 |
| Source-first, no retrieval hints | 16/20 | 4/4 | 4/4 | 24/28 | 14.65 ms | 853 B | $0.001617 |
| Source-first, action field hints | 9/20 | 4/4 | 4/4 | 17/28 | 0.95 ms | 666 B | $0.001164 |
| Source-first, hybrid with compact citations | 15/20 | 3/4 | 4/4 | 22/28 | 15.51 ms | 754 B | $0.001443 |

Source-first with no retrieval hints had two action gains and two action losses against the incumbent. It recovered the rescheduled Saturday piano lesson and the joint Saturday/yellow-binder request. Its packet contained the revised supper time, and the reader returned null. Every arm exposed the quiet reminder instruction and returned null for the boolean setting. The exact scorer counted “Monday morning after we're back,” “Tuesdays,” and “19:00” as different from the corresponding gold strings. The counts in the table preserve the frozen scoring rule.

The field-hint arm returned outdated values for the library pickup and arrival time, the campsite meeting point, and the supper club destination thread. Its packets served the previous statements and omitted the newer ones on all three requests. The two source-first arms without retrieval hints served both old and new statements in those cases, and the reader used the newer values. That co-exposure leaves resolution to the reader, which this small panel only partly tests. The native incumbent also served both club thread names on the supper case. Its reader selected the newer thread.

The source-first writer used zero model calls and had a 22.1 ms median per two-message exchange. The native writer used 80 calls costing $0.014602 and had a 6,763.5 ms median. The complete transfer cost $0.020127 over 179 provider calls, including 99 distinct reader calls, with no pending reservation. Reader costs in the table attribute shared responses to each arm that used them, so their sum can exceed the amount charged for reading. All 112 arm-by-request trials returned parseable responses.

Four invented conversations establish a narrow transfer check. The no-hint result warrants further evaluation with real consented histories and longer retention intervals. The field-hint losses show that legitimate tool schemas alone failed to identify the latest contextual change reliably in this panel.
