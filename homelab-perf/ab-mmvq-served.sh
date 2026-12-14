set -u
LLAMA=/nix/store/ph37m90a3z92fkz06n3fn6iv37ka14gp-llama-cpp-1.1.0/bin/llama-server
run() {
  LABEL=$1; shift
  echo "=== $LABEL ==="
  env CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCM_VISIBLE_DEVICES=-1 "$@" $LLAMA \
     --model /srv/llm-models/models/gguf/Qwen4-35B-A3B-Unbound-IQ4_XS-00001-of-00002.gguf \
     --model-draft /srv/llm-models/drafts/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
     --mmproj /srv/llm-models/models/gguf/mmproj-Qwen4-35B-A3B-Unbound-BF16.gguf \
     --device Vulkan1 --override-tensor per_layer_token_embd=CPU \
     --ctx-size 65536 --parallel 1 --batch-size 8192 --ubatch-size 512 \
     --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-dflash \
     --host 127.0.0.1 --port 8099 >/tmp/bench-$LABEL.out 2>/tmp/bench-$LABEL.err &
  PID=$!
  ok=0
  for i in $(seq 1 180); do
    if curl -sf -m 2 http://127.0.0.1:8099/health >/dev/null 2>&1; then ok=1; break; fi
    sleep 1
  done
  if [ "$ok" != "1" ]; then echo "server failed to become healthy"; tail -5 /tmp/bench-$LABEL.err; kill $PID 2>/dev/null; return; fi
  curl -s -m 400 http://127.0.0.1:8099/v1/completions -H 'Content-Type: application/json' -d @/tmp/req64m.json > /tmp/bench-$LABEL.json
  jq -c '.timings' /tmp/bench-$LABEL.json
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  sleep 3
}
run base
run mmvq GGML_VK_FORCE_MMVQ=1
