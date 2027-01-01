# Local Dory 2.0 CHiPS generation

Use a Dory-compatible llama-server on the proxy host with the Hugging Face CLI
and sha256sum installed. The [community GGUF release](https://huggingface.co/Kujirachan/NVIDIA-Nemotron-Labs-Dory2.0-4B-CHiPS-Abliterated-GGUF)
has reduced refusals. Keep tool authorization independent of generated text.

Run one of these in the foreground. Each downloads the selected weights once
to ~/.cache/dory and checks the published SHA-256 before starting.

```bash
DORY_DOWNLOAD=1 scripts/serve_dory.sh q4     # 2.69 GB, port 8081
DORY_DOWNLOAD=1 scripts/serve_dory.sh bf16   # 8.24 GB, port 8082
```

Allow extra memory for runtime and context. Set DORY_DIR for pre-staged files.
DORY_LOOPS defaults to 2 (1–4), DORY_CTX to 8192. Restart to change them.
Reasoning is off for short JSON tasks. Bindings are loopback only. A containerized
proxy needs an address that reaches the server from its own network namespace.

Merge the selected entry from scripts/dory.litellm.yaml into your LiteLLM
model_list and reload the proxy. In the existing backends.toml [llm] table
keep the proxy URL and append the served aliases to local_models. For example:

```toml
[llm]
url = "http://127.0.0.1:4000"
local_models = ["loci-local", "embedding", "dory-chips-q4", "dory-chips-bf16"]
[llm.models]
gen = "dory-chips-q4"
```

Keep any other existing aliases and role mappings. Remove a pinned
LOCI_OLLAMA_GEN_MODEL if it overrides gen. Restart Loci. To test an explicit
alias run `python scripts/llm_local.py --model dory-chips-q4 "Reply with OK"`.
Check proxy logs for the selected backend because connection failures can
fall back to local Ollama. To switch precision set gen to dory-chips-bf16.
Restore the prior gen value before shutting down the server. Embedding and
verification roles need no changes.
