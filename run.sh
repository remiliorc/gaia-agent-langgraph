#!/usr/bin/env bash
# Prepara el entorno y ejecuta el agente GAIA. Uso: ./run.sh (prueba)  |  ./run.sh submit (envía)
set -e
cd "$(dirname "$0")"
PY="${PY:-python3}"
if [ ! -d .venv ] || [ requirements.txt -nt .venv ]; then
  echo ">> Creando entorno virtual e instalando dependencias (solo la primera vez)..."
  [ -d .venv ] || "$PY" -m venv .venv
  ./.venv/bin/pip install -q --upgrade pip
  ./.venv/bin/pip install -q -r requirements.txt && touch .venv
fi
[ -f .env ] && { set -a; . ./.env; set +a; }   # optional overrides (LLM_MODEL, LLM_BASE_URL...)
: "${HF_USERNAME:?set HF_USERNAME (your Hugging Face username)}"
: "${AGENT_CODE_URL:?set AGENT_CODE_URL (public link to your code)}"
if [ "$1" = "submit" ]; then ./.venv/bin/python -u run_local.py; else ./.venv/bin/python -u run_local.py --dry; fi
