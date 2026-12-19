#!/bin/bash
# start|stop|status|token for the receipt console.
# default bind is 127.0.0.1: nothing outside the machine can reach the console.
# to expose it, set BIND to a private-network address you control (e.g. a VPN/tailnet IP).
# the server refuses any non-loopback bind unless a token file exists.
# jev renders through chromium, so an alsa shim may be needed; used only if present.
A=$(cd "$(dirname "$0")/../.." && pwd)
cd "$A" || exit 1
BIND=${BIND:-127.0.0.1}
PORT=${PORT:-18700}
PIDF=logs/web/uiserve.pid
LOGF=logs/web/uiserve.log
TOKF=logs/web/token
case "$1" in
start)
  mkdir -p logs/web/uploads
  if [ ! -f "$TOKF" ]; then umask 077; head -c 32 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 28 > "$TOKF"; fi
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "already running, pid $(cat "$PIDF")"; exit 0; fi
  ALSA=$A/tests/localdeps/alsa/usr/lib/x86_64-linux-gnu
  [ -d "$ALSA" ] && export LD_LIBRARY_PATH="$ALSA${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  nohup venv/bin/python repo/tests/uiserve.py --bind "$BIND" --port "$PORT" \
    --token "$(cat "$TOKF")" --max-concurrent 1 >> "$LOGF" 2>&1 &
  echo $! > "$PIDF"
  sleep 3
  if kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    echo "RUNNING pid $(cat "$PIDF")"
    echo "URL   http://$BIND:$PORT/"
    echo "TOKEN $(cat "$TOKF")"
  else
    echo "FAILED to start; last log lines:"; tail -12 "$LOGF"; exit 1
  fi
  ;;
stop)
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then kill "$(cat "$PIDF")" && echo "stopped pid $(cat "$PIDF")"; else echo "was not running"; fi
  rm -f "$PIDF"
  ;;
status)
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "running pid $(cat "$PIDF")"; else echo "not running"; fi
  ;;
token) cat "$TOKF" 2>/dev/null; echo ;;
*) echo "usage: $0 start|stop|status|token" ;;
esac
