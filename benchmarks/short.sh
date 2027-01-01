#!/bin/sh
: "${1:?give the name of a configured model, for example: sh benchmarks/short.sh nemochonk}"
set -eu
cd "$(dirname "$0")"
sed "s|\"model\": *\"[^\"]*\"|\"model\": \"$1\"|" short.json | curl --fail-with-body --silent --show-error \
  http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary @-
