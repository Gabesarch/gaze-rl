#!/bin/bash

cleanup_vllm_server() {
  echo "[INFO] Cleaning up resources..."
  if pgrep -f "vllm serve" >/dev/null 2>&1; then
    echo "[INFO] Killing vLLM server process..."
    pkill -f "vllm serve"
  fi
}

handle_interrupt_and_exit() {
  echo "[INFO] Interrupt received, exiting..."
  trap - EXIT INT TERM
  cleanup_vllm_server
  exit 130
}

llm_judge_setup_and_start() {

  GPU_MEMORY_UTILIZATION_LLM_JUDGE=0.3

  trap cleanup_vllm_server EXIT
  trap handle_interrupt_and_exit INT TERM

  if [ "$START_VLLM_JUDGE_SERVER" -eq 1 ]; then
    VLLM_JUDGE_LOG_DIR="${VLLM_JUDGE_LOG_DIR:-$ROOT_PATH/vllm_logs}"
    VLLM_LOG_SUFFIX="${TRAINER_EXPERIMENT_SUFFIX:-no_suffix}"
    VLLM_LOG_SUFFIX="${VLLM_LOG_SUFFIX//[^[:alnum:]_.-]/_}"
    VLLM_LOG_RANDOM_ID="$(printf "%04d" "$((RANDOM % 10000))")"
    VLLM_JUDGE_LOG_FILE="${VLLM_JUDGE_LOG_DIR}/vllm_judge_${VLLM_JUDGE_PORT}_${DATE_TIME}_${VLLM_LOG_SUFFIX}_${VLLM_LOG_RANDOM_ID}.txt"
    mkdir -p "$VLLM_JUDGE_LOG_DIR"
    echo "Starting vLLM judge server at port ${VLLM_JUDGE_PORT}"
    echo "vLLM judge log file: ${VLLM_JUDGE_LOG_FILE}"

    VLLM_SERVER_DEV_MODE=1 vllm serve "$VLLM_JUDGE_MODEL_PATH" \
      --port "$VLLM_JUDGE_PORT" \
      --served-model-name "$VLLM_JUDGE_MODEL_NAME" \
      --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION_LLM_JUDGE" \
      --tensor-parallel-size "$NUM_GPUS" \
      --uvicorn-log-level info \
      --max-model-len 32768 \
      --enable-sleep-mode \
      --enforce-eager \
      --dtype bfloat16 \
      --chat-template "$VLLM_JUDGE_CHAT_TEMPLATE" \
      --api-key "$VLLM_JUDGE_API_KEY" > "$VLLM_JUDGE_LOG_FILE" 2>&1 &

    echo "Waiting for vLLM judge server to be ready..."
    VLLM_READY=0
    for i in $(seq 1 90); do
      if curl --noproxy "*" -fsS \
        -H "Authorization: Bearer ${VLLM_JUDGE_API_KEY}" \
        "http://127.0.0.1:${VLLM_JUDGE_PORT}/v1/models" >/dev/null; then
        VLLM_READY=1
        echo "vLLM judge server is ready."
        break
      fi
      sleep 10
    done

    if [ "$VLLM_READY" -ne 1 ]; then
      echo "Error: vLLM judge server did not become ready on port ${VLLM_JUDGE_PORT}"
      exit 1
    fi

    curl --noproxy "*" -fsS -X POST \
      -H "Authorization: Bearer ${VLLM_JUDGE_API_KEY}" \
      "http://127.0.0.1:${VLLM_JUDGE_PORT}/reset_prefix_cache" >/dev/null

    curl --noproxy "*" -fsS -X POST \
      -H "Authorization: Bearer ${VLLM_JUDGE_API_KEY}" \
      "http://127.0.0.1:${VLLM_JUDGE_PORT}/reset_mm_cache" >/dev/null

    curl --noproxy "*" -fsS -X POST \
      -H "Authorization: Bearer ${VLLM_JUDGE_API_KEY}" \
      "http://127.0.0.1:${VLLM_JUDGE_PORT}/sleep?level=1" >/dev/null

    echo "Waiting for vLLM judge server to enter sleep..."
    SLEEP_READY=0
    for i in $(seq 1 60); do
      status=$(curl --noproxy "*" -fsS \
        -H "Authorization: Bearer ${VLLM_JUDGE_API_KEY}" \
        "http://127.0.0.1:${VLLM_JUDGE_PORT}/is_sleeping" | tr -d '[:space:]')
      if echo "$status" | grep -Eq '(^true$|"sleeping":true|"is_sleeping":true)'; then
        SLEEP_READY=1
        echo "vLLM judge server is sleeping."
        break
      fi
      sleep 1
    done

    if [ "$SLEEP_READY" -ne 1 ]; then
      echo "Warning: timed out waiting for vLLM judge server sleep state; last status: ${status}"
    fi
  fi
}
