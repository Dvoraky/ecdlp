#!/usr/bin/env bash
# Campanha "fases sob superposição" (MPS) para primos pequenos: um processo Python por vez,
# cada um com teto de memória MEM (via scripts/py). Resultados: uma linha JSON por execução.
#   PY=.venv/bin/python scripts/run_mps_shots_campanha.sh resultados/mps_shots_pequenas.jsonl \
#       "3:256 5:256 7:256 11:64 13:64"        # primo:shots
set -u
OUT="${1:-resultados/mps_shots_pequenas.jsonl}"
PRIMOS="${2:-3:256 5:256 7:256 11:64 13:64}"
export MEM="${MEM:-3G}" PYTHONPATH="${PYTHONPATH:-.}"
cd "$(dirname "$0")/.."
roda() { timeout "${TIMEOUT:-3600}" scripts/py scripts/run_mps_shots.py --out "$OUT" "$@" >/dev/null \
         || echo "falhou ou excedeu o limite: $*" >&2; }
# 1) reconfirmação dos números já publicados (mesmas sementes e shots dos testes)
roda --p 3 --kind div --shots 48
roda --p 3 --kind mul --shots 48
roda --p 3 --kind div --shots 48 --drop-zfix
roda --p 5 --kind div --shots 32
roda --p 5 --kind mul --shots 32
# 2) campanha ampliada: positivo e controle negativo, blocos D e M
for ps in $PRIMOS; do
  p="${ps%%:*}"; shots="${ps##*:}"
  for k in div mul; do
    roda --p "$p" --kind "$k" --shots "$shots"
    roda --p "$p" --kind "$k" --shots "$shots" --drop-zfix
  done
done
