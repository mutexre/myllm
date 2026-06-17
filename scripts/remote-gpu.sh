#!/usr/bin/env bash
# Remote CUDA workflow: build context streams from this repo to a GPU host over SSH.
# No git clone / rsync on the remote — only Docker + NVIDIA Container Toolkit there.
#
# One-time setup (from repo root on your laptop):
#   REMOTE=ssh://user@gpu-host ./scripts/remote-gpu.sh setup
#
# Requires passwordless SSH (public key) — Docker context cannot prompt for a password:
#   ssh-copy-id user@gpu-host
#
# Build image on remote (context = local tree, daemon = remote):
#   ./scripts/remote-gpu.sh build
#
# Train (checkpoints in Docker volume myllm-runs on the GPU host):
#   ./scripts/remote-gpu.sh train -- --plain --backend cuda --steps 50000 ...
#
# Other services: eval, infer, bench, tensorboard (same pattern)
#
# Optional: DOCKER_CONTEXT=my-gpu REMOTE=ssh://user@host ./scripts/remote-gpu.sh setup

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CONTEXT="${DOCKER_CONTEXT:-gpu}"

docker_ctx() {
  docker --context "$CONTEXT" "$@"
}

verify_ssh() {
  local ssh_host=$1
  echo "Checking SSH to ${ssh_host}..."
  if ssh -o ConnectTimeout=15 -o BatchMode=yes "$ssh_host" "echo ok" >/dev/null 2>&1; then
    return 0
  fi
  echo "Key-based SSH failed (BatchMode)." >&2
  if [[ -t 0 ]]; then
    echo "Trying interactive SSH — enter your password if prompted..." >&2
    if ssh -o ConnectTimeout=15 "$ssh_host" "echo ok"; then
      echo >&2
      echo "Password SSH works in a terminal, but build/train still need an SSH key." >&2
      echo "  ssh-copy-id ${ssh_host}" >&2
      echo "  then re-run: REMOTE=${REMOTE} $0 setup" >&2
      exit 1
    fi
  fi
  echo "error: cannot SSH to ${ssh_host}." >&2
  echo "  try: ssh ${ssh_host}" >&2
  echo "  for docker context you need: ssh-copy-id ${ssh_host}" >&2
  echo "  non-default port: REMOTE=ssh://user@host:2222" >&2
  exit 1
}

case "${1:-}" in
  setup)
    docker context create "$CONTEXT" --docker "host=${REMOTE:?set REMOTE=ssh://user@gpu-host}" \
      2>/dev/null || docker context update "$CONTEXT" --docker "host=$REMOTE"
    echo "Using context '$CONTEXT' -> $REMOTE"
    ssh_host="${REMOTE#ssh://}"
    verify_ssh "$ssh_host"
    echo "Checking remote Docker..."
    if ! docker_ctx info >/dev/null 2>&1; then
      echo "error: SSH works but remote Docker is unavailable." >&2
      echo "  on ${ssh_host}: install Docker + add your user to the docker group, or use ssh://user@host if rootless." >&2
      docker_ctx info 2>&1 | tail -5 >&2 || true
      exit 1
    fi
    docker_ctx info -f '{{.Name}} ({{.ServerVersion}})'
    ;;
  use)
    docker context use "$CONTEXT"
    ;;
  build)
    docker_ctx compose build
    ;;
  stop)
    shift
    pattern="${1:-myllm-train}"
    echo "Stopping containers matching '${pattern}' on remote..."
    ids=$(docker_ctx ps -q --filter "name=${pattern}" 2>/dev/null || true)
    if [[ -z "${ids:-}" ]]; then
      echo "No matching containers."
      exit 0
    fi
    docker_ctx stop -t 5 $ids
    ;;
  train|eval|infer|bench|tensorboard)
    service=$1
    shift
    if [[ ${1:-} == "--" ]]; then
      shift
    fi
    # Detach + logs -f so Ctrl-C hits this shell (not the SSH docker client attach
    # stream, which often leaves the remote container running).
    container_name="myllm-${service}-$$"
    stop_container() {
      docker_ctx stop -t 5 "$container_name" 2>/dev/null || true
    }
    trap 'echo >&2; echo "Stopping ${container_name}..." >&2; stop_container; exit 130' INT TERM
    service_args=()
    for arg in "$@"; do
      arg="${arg#"${arg%%[![:space:]]*}"}"
      arg="${arg%"${arg##*[![:space:]]}"}"
      if [[ -n "$arg" ]]; then
        service_args+=("$arg")
      fi
    done
    docker_ctx compose run -d --rm --name "$container_name" "$service" "${service_args[@]}"
    docker_ctx logs -f "$container_name"
    status=$?
    trap - INT TERM
    exit "$status"
    ;;
  up)
    shift
    docker_ctx compose up "$@"
    ;;
  *)
    echo "usage: $0 {setup|use|build|stop|train|eval|infer|bench|tensorboard|up} [args...]" >&2
    echo "  setup requires REMOTE=ssh://user@gpu-host" >&2
    exit 1
    ;;
esac
