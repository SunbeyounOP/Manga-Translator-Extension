#!/usr/bin/env bash
# MangaTranslator backend launcher for macOS.
#
#   ./start-backend.sh                    start in this terminal (asks for the mode)
#   ./start-backend.sh --mode local       start without asking: api | local | both
#   ./start-backend.sh -d [--mode both]   start in the background (logs: backend.log)
#   ./start-backend.sh status             show what is running
#   ./start-backend.sh stop               stop the backend (and Ollama if this script started it)
#
# Modes:
#   api    translate with a cloud LLM (Google, OpenAI, ...). Lightest.
#   local  translate on this Mac with Ollama + Hy-MT3 (other models via MT_LOCAL_MODEL). No API key needed.
#   both   both of the above.
#
# Compatible with the macOS system bash (3.2).

set -u

ROOT="$(cd "$(dirname "$0")" && pwd)"
SCRIPT="$ROOT/$(basename "$0")"
BACKEND_DIR="$ROOT/backend"
RUN_DIR="$ROOT/.run"
PY="$BACKEND_DIR/.venv/bin/python"

BACKEND_URL="http://127.0.0.1:7677"
OLLAMA_ADDR="127.0.0.1:11434"
OLLAMA_URL="http://$OLLAMA_ADDR"
LOCAL_MODEL="${MT_LOCAL_MODEL:-hf.co/tencent/Hy-MT3-1.8B-GGUF:Q8_0}"  # alt: hf.co/tencent/Hy-MT3-7B-GGUF:Q4_K_M (better, ~4x slower)

MODE_FILE="$RUN_DIR/last_mode"
RUNNER_PID_FILE="$RUN_DIR/runner.pid"
BACKEND_PID_FILE="$RUN_DIR/backend.pid"
OLLAMA_PID_FILE="$RUN_DIR/ollama.pid"   # only exists when this script started Ollama
CURRENT_MODE_FILE="$RUN_DIR/current_mode"
BACKEND_LOG="$ROOT/backend.log"
OLLAMA_LOG="$ROOT/ollama.log"

mkdir -p "$RUN_DIR"

# ── helpers ──────────────────────────────────────────────────────────────────

say()  { printf '%s\n' "$*"; }
warn() { printf '⚠️  %s\n' "$*" >&2; }
die()  { printf '❌ %s\n' "$*" >&2; exit 1; }

pid_alive() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; }
read_pid()  { [ -f "$1" ] && cat "$1" 2>/dev/null; }

http_ok() { curl -s -m 2 -o /dev/null -w '%{http_code}' "$1" 2>/dev/null | grep -q '^200$'; }

valid_mode() { case "${1:-}" in api|local|both) return 0 ;; *) return 1 ;; esac; }
needs_local() { [ "$1" = "local" ] || [ "$1" = "both" ]; }

mode_label() {
  case "$1" in
    api)   say "API (LLM trên cloud)" ;;
    local) say "Local (Ollama + ${LOCAL_MODEL##*/})" ;;
    both)  say "Both (API + Local)" ;;
    *)     say "$1" ;;
  esac
}

# Print one JSON field from stdin (dotted path), or nothing. Uses the system python3.
json_get() {
  python3 -I -c '
import json, sys
try:
    v = json.load(sys.stdin)
    for k in sys.argv[1].split("."):
        v = v[int(k)] if isinstance(v, list) else v[k]
    print(v if not isinstance(v, (dict, list)) else json.dumps(v, ensure_ascii=False))
except Exception:
    pass' "$1"
}

ollama_has_model() {
  curl -s -m 3 "$OLLAMA_URL/api/tags" 2>/dev/null | python3 -I -c '
import json, sys
try:
    names = {m.get("name") for m in json.load(sys.stdin).get("models", [])}
except Exception:
    sys.exit(1)
sys.exit(0 if sys.argv[1] in names else 1)' "$LOCAL_MODEL"
}

# ── mode selection ───────────────────────────────────────────────────────────

choose_mode() {  # $1 = mode from --mode (may be empty); prints the chosen mode
  local requested="${1:-}" last=""
  last="$(read_pid "$MODE_FILE")"
  valid_mode "$last" || last="api"

  if [ -n "$requested" ]; then
    valid_mode "$requested" || die "Chế độ không hợp lệ: '$requested' (dùng api | local | both)"
    say "$requested"; return
  fi
  if [ ! -t 0 ]; then  # not interactive: reuse the last choice
    say "$last"; return
  fi

  local default_num=1
  [ "$last" = "local" ] && default_num=2
  [ "$last" = "both" ] && default_num=3
  {
    say ""
    say "Chọn chế độ chạy backend:"
    say "  1) API    – dịch bằng LLM trên cloud (cần API key). Nhẹ nhất."
    say "  2) Local  – dịch trên máy bằng Ollama + Hy-MT3. Tốn thêm khoảng 6 GB RAM."
    say "  3) Both   – cả hai."
  } >&2
  local answer=""
  printf 'Lựa chọn [Enter = %s – %s]: ' "$default_num" "$last" >&2
  read -r answer
  case "${answer:-$default_num}" in
    1|api) say "api" ;;
    2|local) say "local" ;;
    3|both) say "both" ;;
    *) die "Lựa chọn không hợp lệ: $answer" ;;
  esac
}

# ── Ollama ───────────────────────────────────────────────────────────────────

ensure_ollama() {  # starts Ollama if needed; makes sure the model is downloaded
  command -v ollama >/dev/null 2>&1 || die "Chưa cài Ollama. Cài bằng: brew install ollama"

  if http_ok "$OLLAMA_URL/api/version"; then
    say "• Ollama đã chạy sẵn ở $OLLAMA_ADDR – dùng lại (script sẽ không tắt nó)."
  else
    say "• Đang bật Ollama ở $OLLAMA_ADDR ..."
    OLLAMA_HOST="$OLLAMA_ADDR" OLLAMA_NUM_PARALLEL=4 OLLAMA_FLASH_ATTENTION=1 \
      OLLAMA_KEEP_ALIVE=30m nohup ollama serve >>"$OLLAMA_LOG" 2>&1 </dev/null &
    echo $! >"$OLLAMA_PID_FILE"
    local i
    for i in $(seq 1 30); do http_ok "$OLLAMA_URL/api/version" && break; sleep 1; done
    http_ok "$OLLAMA_URL/api/version" || die "Ollama không khởi động được – xem $OLLAMA_LOG"
  fi

  if ! ollama_has_model; then
    warn "Chưa có model dịch: $LOCAL_MODEL (khoảng 2–5 GB)."
    local answer="n"
    if [ -t 0 ]; then
      printf 'Tải ngay? [y/N]: ' >&2
      read -r answer
    fi
    case "$answer" in
      y|Y|yes) OLLAMA_HOST="$OLLAMA_ADDR" ollama pull "$LOCAL_MODEL" || die "Tải model thất bại." ;;
      *) warn "Bỏ qua. Chế độ Local sẽ báo lỗi cho tới khi bạn chạy: OLLAMA_HOST=$OLLAMA_ADDR ollama pull $LOCAL_MODEL" ;;
    esac
  fi

  # Load the model into memory in the background while the backend starts, so
  # the first page does not wait for it (an empty prompt only loads the model).
  if ollama_has_model; then
    say "• Nạp sẵn model dịch vào RAM (chạy nền) ..."
    curl -s -m 300 -X POST "$OLLAMA_URL/api/generate" \
      -d "{\"model\":\"$LOCAL_MODEL\",\"keep_alive\":\"30m\",\"options\":{\"num_ctx\":1024}}" >/dev/null 2>&1 </dev/null &
  fi
}

stop_owned_ollama() {
  local pid
  pid="$(read_pid "$OLLAMA_PID_FILE")"
  if pid_alive "$pid"; then
    say "• Tắt Ollama (pid $pid) do script này đã bật."
    kill "$pid" 2>/dev/null
    local i
    for i in $(seq 1 10); do pid_alive "$pid" || break; sleep 1; done
    pid_alive "$pid" && kill -9 "$pid" 2>/dev/null
  fi
  rm -f "$OLLAMA_PID_FILE"
}

# ── status ───────────────────────────────────────────────────────────────────

print_status() {
  local mode runner backend_pid health device ollama_pid ollama_ver loaded
  mode="$(read_pid "$CURRENT_MODE_FILE")"
  runner="$(read_pid "$RUNNER_PID_FILE")"
  backend_pid="$(read_pid "$BACKEND_PID_FILE")"

  say ""
  say "──────────── MangaTranslator – trạng thái ────────────"
  if health="$(curl -s -m 2 "$BACKEND_URL/health" 2>/dev/null)" && [ -n "$health" ]; then
    device="$(printf '%s' "$health" | json_get device)"
    say "Backend   : ✅ đang chạy  $BACKEND_URL  (pid ${backend_pid:-?}, GPU: ${device:-?})"
    say "Chế độ    : $(mode_label "${mode:-?}")"
  else
    if pid_alive "$backend_pid"; then
      say "Backend   : ⏳ đang khởi động (pid $backend_pid)"
    else
      say "Backend   : ⛔ không chạy"
    fi
    [ -n "$mode" ] && pid_alive "$runner" && say "Chế độ    : $(mode_label "$mode")"
  fi

  ollama_pid="$(read_pid "$OLLAMA_PID_FILE")"
  if ollama_ver="$(curl -s -m 2 "$OLLAMA_URL/api/version" 2>/dev/null | json_get version)" && [ -n "$ollama_ver" ]; then
    if pid_alive "$ollama_pid"; then
      say "Ollama    : ✅ đang chạy  $OLLAMA_URL  (v$ollama_ver, script quản lý, pid $ollama_pid)"
    else
      say "Ollama    : ✅ đang chạy  $OLLAMA_URL  (v$ollama_ver, bật bên ngoài script)"
    fi
    if ollama_has_model; then
      loaded="$(curl -s -m 2 "$OLLAMA_URL/api/ps" 2>/dev/null | python3 -I -c '
import json, sys
try:
    ms = json.load(sys.stdin).get("models", [])
except Exception:
    ms = []
m = next((m for m in ms if m.get("name") == sys.argv[1]), None)
print("đang nạp trong RAM (%.1f GB)" % (m.get("size", 0) / 1e9) if m else "đã tải, chưa nạp (nạp ở lần dịch đầu)")' "$LOCAL_MODEL")"
      say "Model dịch: ✅ $LOCAL_MODEL – $loaded"
    else
      say "Model dịch: ❌ chưa tải $LOCAL_MODEL"
    fi
  else
    if needs_local "${mode:-api}"; then say "Ollama    : ❌ không chạy (chế độ hiện tại cần Ollama)"; else say "Ollama    : – không chạy (không cần cho chế độ API)"; fi
  fi
  say "Log       : $BACKEND_LOG"
  say "            $OLLAMA_LOG"
  say "Lệnh      : ./start-backend.sh status | stop"
  say "──────────────────────────────────────────────────────"
}

# ── run (foreground lifecycle) ───────────────────────────────────────────────

BACKEND_CHILD=""

cleanup() {
  trap - INT TERM HUP EXIT
  if pid_alive "$BACKEND_CHILD"; then
    say ""
    say "• Đang tắt backend (pid $BACKEND_CHILD) ..."
    kill -TERM "$BACKEND_CHILD" 2>/dev/null
    local i
    for i in $(seq 1 15); do pid_alive "$BACKEND_CHILD" || break; sleep 1; done
    pid_alive "$BACKEND_CHILD" && kill -9 "$BACKEND_CHILD" 2>/dev/null
  fi
  stop_owned_ollama
  rm -f "$BACKEND_PID_FILE" "$RUNNER_PID_FILE" "$CURRENT_MODE_FILE"
  say "• Đã tắt."
}

run_foreground() {  # $1 = mode
  local mode="$1"
  [ -x "$PY" ] || die "Chưa có môi trường Python: $PY"
  if http_ok "$BACKEND_URL/health"; then
    warn "Backend đã chạy rồi."
    print_status
    exit 1
  fi

  echo "$mode" >"$MODE_FILE"
  echo "$mode" >"$CURRENT_MODE_FILE"
  echo $$ >"$RUNNER_PID_FILE"
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap 'exit 129' HUP

  say "• Chế độ: $(mode_label "$mode")"
  needs_local "$mode" && ensure_ollama

  say "• Đang khởi động backend ở $BACKEND_URL ..."
  (
    cd "$BACKEND_DIR" || exit 1
    export PYTORCH_ENABLE_MPS_FALLBACK=1 MT_HOST=127.0.0.1 MT_MODE="$mode" \
      MT_OLLAMA_URL="$OLLAMA_URL" MT_LOCAL_MODEL="$LOCAL_MODEL"
    exec "$PY" main.py
  ) &
  BACKEND_CHILD=$!
  echo "$BACKEND_CHILD" >"$BACKEND_PID_FILE"

  # Print the status table once the backend answers (without blocking the logs).
  (
    local i
    for i in $(seq 1 180); do
      http_ok "$BACKEND_URL/health" && { print_status; exit 0; }
      pid_alive "$BACKEND_CHILD" || exit 0
      sleep 1
    done
  ) &

  wait "$BACKEND_CHILD"
}

# ── commands ─────────────────────────────────────────────────────────────────

cmd_start() {
  local mode_arg="" detach=0
  while [ $# -gt 0 ]; do
    case "$1" in
      --mode) mode_arg="${2:-}"; shift 2 ;;
      --mode=*) mode_arg="${1#--mode=}"; shift ;;
      -d|--detach|--background) detach=1; shift ;;
      -h|--help) sed -n '2,16p' "$SCRIPT"; exit 0 ;;
      *) die "Tham số không hợp lệ: $1 (xem ./start-backend.sh --help)" ;;
    esac
  done

  local mode
  mode="$(choose_mode "$mode_arg")" || exit 1

  if [ "$detach" -eq 0 ]; then
    run_foreground "$mode"
    return
  fi

  if http_ok "$BACKEND_URL/health"; then
    warn "Backend đã chạy rồi."
    print_status
    exit 1
  fi
  say "• Chạy nền, chế độ $(mode_label "$mode"). Log: $BACKEND_LOG"
  nohup "$SCRIPT" __run "$mode" >>"$BACKEND_LOG" 2>&1 </dev/null &
  local i
  for i in $(seq 1 180); do
    http_ok "$BACKEND_URL/health" && break
    if ! pid_alive "$(read_pid "$RUNNER_PID_FILE")" && [ "$i" -gt 5 ]; then
      die "Backend không khởi động được – xem $BACKEND_LOG"
    fi
    sleep 1
  done
  print_status
}

cmd_stop() {
  local runner backend_pid
  runner="$(read_pid "$RUNNER_PID_FILE")"
  backend_pid="$(read_pid "$BACKEND_PID_FILE")"
  if pid_alive "$runner"; then
    say "• Gửi lệnh tắt tới tiến trình quản lý (pid $runner) ..."
    kill -TERM "$runner" 2>/dev/null
    local i
    for i in $(seq 1 25); do pid_alive "$runner" || break; sleep 1; done
    pid_alive "$runner" && warn "Tiến trình $runner chưa thoát."
  elif pid_alive "$backend_pid"; then
    say "• Tắt backend (pid $backend_pid) ..."
    kill -TERM "$backend_pid" 2>/dev/null
    stop_owned_ollama
  else
    local port_pid
    port_pid="$(lsof -tiTCP:7677 -sTCP:LISTEN 2>/dev/null | head -1)"
    if [ -n "$port_pid" ]; then
      warn "Cổng 7677 đang được dùng bởi pid $port_pid nhưng không do script này bật."
      warn "Nếu đó là backend cũ, tắt bằng: kill $port_pid"
    else
      say "• Backend không chạy."
    fi
    stop_owned_ollama
  fi
  rm -f "$BACKEND_PID_FILE" "$RUNNER_PID_FILE" "$CURRENT_MODE_FILE"
}

case "${1:-start}" in
  status) print_status ;;
  stop)   cmd_stop ;;
  __run)  run_foreground "${2:?mode}" ;;  # internal: used by --detach
  start)  shift 2>/dev/null; cmd_start "$@" ;;
  *)      cmd_start "$@" ;;
esac
