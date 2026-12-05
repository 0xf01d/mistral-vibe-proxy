#!/bin/sh
# Refresh the vendored model catalog (data/models.json).
#
# The catalog is compiled into the binary, so this file is the only thing that
# decides which model ids the proxy advertises. Refresh it on purpose, review
# the diff, and commit it: a stale catalog is a cosmetic problem, an unreviewed
# one is a supply-chain problem.
set -eu
repo=$(cd "$(dirname "$0")/.." && pwd)
url=${1:-https://raw.githubusercontent.com/morawskidotmy/mistral-models/main/models.json}
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT

curl -fsS -m 60 -o "$tmp" "$url"
python3 - "$tmp" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
models = doc.get("models")
if not isinstance(models, list) or not models:
    sys.exit("catalog has no models array")
ids = [i for m in models for i in m.get("api_ids", []) if isinstance(i, str)]
if len(ids) < 20:
    sys.exit("catalog parsed only %d ids" % len(ids))
print("catalog: %d models, %d ids, updated_at %s" % (len(models), len(ids), doc.get("updated_at")))
PY
mv "$tmp" "$repo/data/models.json"
trap - EXIT
sha256sum "$repo/data/models.json"
