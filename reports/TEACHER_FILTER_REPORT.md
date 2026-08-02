# Teacher Filter Report

Raw responses, parsed structures, deterministic normalizations, decisions, latencies, model and
prompt versions, image checksums, and errors are kept separately under
`artifacts/restarted_pod/teacher_*`. Normalization is limited to balanced-object extraction,
whitespace trimming, two-element range-array conversion, and explicit nutrition-key aliases. It
does not create or alter numeric values.

The five BF16 feasibility probes yielded three unparseable Markdown responses and two review-state
JSON responses. The two review responses were schema-valid only after recorded normalization but
had poor grounded food-label agreement and component-total inconsistency. The timed 20-image BF16
batch yielded six unparseable responses and fourteen schema-invalid/catastrophic responses. Thus
the BF16 result is 23 rejected, two review, and zero accepted.

The one Q8 CLI response was valid but remained a feasibility observation rather than an accepted
batch record. The Q8 server produced no response bodies because of the reproducible sampler error.
No rejected, review-state, or feasibility-only output enters the SFT manifest, and grounded labels
were never replaced.

