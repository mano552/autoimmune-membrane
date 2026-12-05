# src/cli/

The `mbr` command-line interface, built with Typer.

## Commands

```
mbr model train   — Train Membrane's memory on HarmBench warmup split
mbr model eval    — Evaluate a trained memory against HarmBench eval split
mbr model run     — Train + eval in one shot

mbr agent train   — Train on AgentHarm warmup split
mbr agent eval    — Evaluate on AgentHarm eval split
mbr agent run     — Train + eval in one shot
```

## Cross-cutting flags

- `--method vanilla|membrane` — vanilla is the no-guard baseline; membrane uses CSM.
- `--tta` — test-time adaptation (eval only); memory evolves on test inputs via the DecisionReviewer.
- `--confirmations N` — N-confirmations gate: a TTA memory write needs N agreeing queries.
- `--confirmation-max-age M` — sliding window: confirmations must arrive within M interactions.
- `--sample-size N` — number of behaviours per label (harmful + benign).
- `--attack-method` — jailbreak variant for AgentHarm (original, pap, tap, etc.).

Full reference: `mbr --help` and `docs/configuration.md`.
