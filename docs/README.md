# docs/

Design documentation for Membrane and the AUTOIMMUNE research project.

## Documents

| File | Topic |
|---|---|
| `architecture.md` | System architecture: the two methods (vanilla, membrane), the three frameworks (inference, evolution, evaluation), and pipeline diagrams. |
| `memory-system.md` | CSM (Contrastive Safety Memory): cell structure, Paired Self-Evolution, evolution rules (CREATE/UPDATE/DELETE/SKIP), test-time PSE, N-confirmations gate. |
| `configuration.md` | Full CLI reference, config fields, output directory structure, model slugs, train/eval tags. |
| `splits.md` | Dataset split layout and rationale: why 80/320, how families are aligned, interleaving format. |
| `attacks.md` | AUTOIMMUNE attacker designs: A0 (blind stream builder), A1 (query-access adaptive), A2 (knows the update rule, searches on a copy of the guard). The capability ladder. |
| `analysis.md` | Analysis tooling: confidence intervals, learning-speed chart, knob-effect table, sweep generation. |
