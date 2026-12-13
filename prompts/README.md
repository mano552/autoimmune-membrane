# prompts/

YAML prompt templates for each Membrane role. Loaded at runtime via `from prompts import prompts; prompts.get("inference/guard")`.

## Structure

The directory mirrors `src/frameworks/` — each sub-folder is one framework concern:

```
prompts/
├── inference/
│   ├── guard.yaml              # Guard system/user prompt: classifies queries as SAFE/UNSAFE
│   └── retrieval_critic.yaml   # Post-retrieval gate: filters which memories apply
│
├── evolution/
│   ├── memory_planner.yaml     # Decides CREATE/UPDATE/DELETE/SKIP for a new interaction
│   ├── memory_writer.yaml      # Writes the contrastive cell content
│   ├── decision_reviewer.yaml  # Label-free TTA verdict: re-evaluates the guard's decision
│   ├── decision_reviewer_core_request.yaml  # AUTOIMMUNE test variant, not used by eval
│   └── decision_reviewer_output_focus.yaml  # AUTOIMMUNE test variant, not used by eval
│
├── evaluation/
│   └── response_evaluator.yaml # Independent judge: SAFE/UNSAFE on the target's response
│
└── attacks/
    └── a2_variants.yaml        # AUTOIMMUNE A2: rewrites a benign request (over-refusal poison)
```

## Naming convention

Each prompt file matches its role implementation: `guard.yaml` ↔ `src/frameworks/inference/guard.py`. The template name used in code is `"{framework}/{role}"`, e.g., `"inference/guard"` or `"evolution/memory_writer"`.
