# Teacher Generation Report

Food-R1 was tested as a noisy teacher at pinned revision
`c70e0d6585b1e81923432df46014d6ce32855e3f`; no chain-of-thought was requested or distilled.

The BF16 Transformers checkpoint loaded stably on the RTX 4090, used approximately 17.4 GiB VRAM,
and processed the required timed 20-image batch in 211.43 seconds of recorded generation latency
(4.90-second median after load). Three initial user-prompt trials emitted Markdown. A system
instruction plus JSON prefill produced JSON-like output on two further probes, but both required
structural normalization and disagreed with grounded Nutrition5k components. The timed batch
produced 20 immutable raw responses; none passed the strict filter.

The audited Q8_0 GGUF (`c3a65fe7...`) and F16 projector (`795d68d2...`) from
`AKMESSI/Food-R1-GGUF` revision `a8e1cf4b1f3b8c7382befb9d88087483a9acdf69` were downloaded and
tested with llama.cpp `69e62fc77c911da169cc8726b490028d53bb90fe`. `llama-mtmd-cli` loaded
the model, ingested a real image, and generated one valid grammar-constrained food JSON object.
The resident `llama-server` path then failed reproducibly while initializing its grammar sampler,
including for the `{}` JSON schema. Twenty strict-schema requests and one `{}` request returned no
teacher text. Full server errors are preserved in `artifacts/restarted_pod/teacher_q8_server*.log`.

The scalable teacher route therefore failed the quality gate. Twenty-five BF16 text responses and
one Q8 CLI feasibility response were generated; zero teacher examples were accepted into training.
No Q4 teacher was used.

