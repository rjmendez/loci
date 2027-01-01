#!/usr/bin/env bash
# Run one pinned CHiPS GGUF on loopback. Download only on explicit request.
set -euo pipefail
case "${1:-q4}" in
  q4) quant=Q4_K_M; port=8081; sha=426bb9d68722ff47a41f8bd6eb5b216675602cdf690f66ea14c844f505e65cef ;;
  bf16) quant=BF16; port=8082; sha=d795a8ee50565d1677ccf6d751e7375bb2a26c0fc92f86e37c73d23cbc7a79e1 ;;
  *) echo "usage: $0 [q4|bf16]" >&2; exit 2 ;;
esac
loops=${DORY_LOOPS:-2}
[[ $loops =~ ^[1-4]$ ]] || { echo "DORY_LOOPS must be 1 through 4" >&2; exit 2; }
name=NVIDIA-Nemotron-Labs-Dory2.0-4B-CHiPS-Abliterated
dir=${DORY_DIR:-$HOME/.cache/dory}
file=$name-$quant.gguf
if [[ ! -f "$dir/$file" && ${DORY_DOWNLOAD:-0} == 1 ]]; then
  hf download "Kujirachan/$name-GGUF" "$file" --local-dir "$dir"
fi
cd "$dir"
echo "$sha  $file" | sha256sum -c -
exec llama-server -m "$file" --alias "dory-chips-${1:-q4}" --host 127.0.0.1 --port "$port" \
  --ctx-size "${DORY_CTX:-8192}" --parallel 1 --jinja --reasoning off --flash-attn on \
  --override-kv "dory2.num_loops=int:$loops,dory2.recurrent_kv_cache_mode=str:per_loop"
