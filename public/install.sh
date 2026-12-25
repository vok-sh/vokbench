#!/bin/sh
set -eu
# The benchmark runner is a part of Vok: this installs Vok when it is not here.
if ! command -v vok >/dev/null 2>&1; then curl -fsSL https://vok.sh/install | sh; fi
echo "Next: vok bench login && vok bench run ai/endpoint -- --url http://127.0.0.1:8000 --submit"
