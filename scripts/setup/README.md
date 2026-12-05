# scripts/setup/

Infrastructure setup scripts for running Membrane on a GPU server.

## Scripts

| Script | Purpose |
|---|---|
| `start_vllm.sh` | Start the vLLM inference server for the target/guard/eval model. Uses `--override-generation-config` for server-side sampling (no client-side sampling params). |
| `start_vllm_pooling.sh` | Start a separate vLLM pooling server for embedding generation (used by the memory vector store). |

These scripts are designed for Kaggle GPU notebooks. The default model for all roles is `vllm:Qwen/Qwen3-8B`.
