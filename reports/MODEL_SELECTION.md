# Model Selection

The final adapter is principal checkpoint step 300. Selection used 24 frozen validation records and
the predeclared lexicographic order, never the frozen 204-record test set.

| Checkpoint | Catastrophic rate | Schema valid | Food/non-food accuracy | Component F1 | Mass MAE |
|---|---:|---:|---:|---:|---:|
| 300 | 50.00% | 50.00% | 100.00% | 60.60% | 44.00 g |
| 375 | 54.17% | 45.83% | 91.67% | 72.00% | 20.78 g |
| 427 | 54.17% | 45.83% | 95.83% | 66.67% | 31.60 g |

Step 300 wins the first three higher-priority gates. Later checkpoints had lower token-level
validation loss and, at step 375, stronger lower-priority component and mass metrics; those facts do
not override the catastrophic/schema gates. The selected adapter is
`/workspace/foodmini-final/adapter`, with adapter-model SHA-256
`679a5b80d5c953eb1d145e13a37ac8e3c3f989e9126603ba1601617cc89c7560`.

The full frozen-test comparison subsequently showed meaningful gains over vanilla on recognition
and mass, but no gain in strict schema validity or catastrophe rate. The checkpoint is the strongest
defensible result of this bounded run, not evidence of a globally best 2B food model.
