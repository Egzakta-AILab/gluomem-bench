# Second synthetic everyday-memory workload

This fixture uses the external workload directory schema supported by the
optimization harness. Its invented project histories were authored separately
from the bundled workload. They include simultaneous projects with reused
names, related active records within the same workspace, teammate records under
a separate account, time-dependent corrections and reversals, raw messages
without fact projections, a forget request, and explicit permission to keep an
answer neutral. Requests include informal English, Spanish, French, and
cross-language retrieval. Each family has its own synthetic account and
workspace, and membership is disjoint across partitions.

The train partition contains six project families. Development contains four
different families. Two further families are reserved under the harness's
`sealed` partition. They are included in source with their labels, so the
partition name marks experimental usage and does not imply external secrecy.
The fixture offers a second synthetic check on transfer across authored
families. It was authored with knowledge of the harness and does not constitute
blind external validation or data from real users.

Pass this directory to the runner's `--workload-dir`. All requests, records and
annotations are fictional. The task renderer grades canonical propositions
with approved source IDs. It therefore measures compatibility with the
structured replay objective, and multilingual requests do not establish
language fluency.
