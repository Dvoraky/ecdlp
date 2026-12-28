#!/usr/bin/env bash
# Teto TOTAL de memória para todos os processos Python do projeto (soma de todos os agentes).
systemctl --user set-property --runtime ecdlp.slice MemoryMax="${TOTAL:-12G}" MemorySwapMax=0
systemctl --user show ecdlp.slice -p MemoryMax -p MemorySwapMax
