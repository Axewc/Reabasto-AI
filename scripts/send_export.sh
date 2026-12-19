#!/usr/bin/env bash
# Send one SAP-style export to POST /ingest. Re-sending the same file is safe: the API
# recognises it by SHA-256 and returns the stored result (200, "duplicate": true).
#
#   API_KEY=... scripts/send_export.sh inbox/ventas_2017-05-24.csv
set -euo pipefail

file="${1:?usage: send_export.sh <file.csv>}"
api_url="${API_URL:-http://127.0.0.1:8000}"
: "${API_KEY:?set API_KEY to one of the keys in API_KEYS}"

curl --fail-with-body --silent --show-error \
  --retry 3 --retry-connrefused --retry-delay 2 \
  -H "X-API-Key: ${API_KEY}" \
  -F "file=@${file};type=text/csv" \
  "${api_url}/ingest"
echo
