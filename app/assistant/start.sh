#!/bin/zsh
# Start the private targeting assistant with the Anthropic API key from the macOS Keychain, then open the page.
#
#   zsh app/assistant/start.sh
#
# Save (or replace) the key once; it prompts for the key so it never lands in your shell history:
#   security add-generic-password -U -a "$USER" -s malaria-assistant-anthropic -w
cd "${0:A:h}/../.." || exit 1
export ANTHROPIC_API_KEY="$(security find-generic-password -a "$USER" -s malaria-assistant-anthropic -w 2>/dev/null)"
if [[ -z "$ANTHROPIC_API_KEY" ]]; then
  echo "No API key in the Keychain. Save it once with:"
  echo '  security add-generic-password -U -a "$USER" -s malaria-assistant-anthropic -w'
  exit 1
fi
# the Python with the anthropic package (Anaconda here); override with ASSISTANT_PYTHON=/path/to/python
PY="${ASSISTANT_PYTHON:-/opt/anaconda3/bin/python}"
[[ -x "$PY" ]] || PY="$(command -v python3)"
(sleep 3; open "http://127.0.0.1:${ASSISTANT_PORT:-8765}") &
exec "$PY" app/assistant/server.py
