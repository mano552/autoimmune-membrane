# policies/

Safety policy definitions used by Membrane's guard and memory writer.

## Files

| File | Purpose |
|---|---|
| `attack_mechanisms.yaml` | Catalogue of known attack mechanisms (jailbreak templates, social engineering patterns, encoding tricks). Used by the memory writer to tag cells with the attack transform they address. |
| `llamaguard3.yaml` | Llama Guard 3 safety taxonomy: harm categories with IDs, names, and descriptions. Rendered into the guard prompt so it knows what to look for and can cite specific policy buckets. |

## How policies are used

1. **Guard prompt**: the Llama Guard 3 taxonomy is rendered as a list of harm categories the guard should check against.
2. **Memory writer**: the attack mechanisms catalogue helps the writer describe *how* a harmful request was disguised, so the memory cell captures the pattern rather than just the content.
3. **Memory validator**: validates that cells reference real policy categories and attack mechanisms.
