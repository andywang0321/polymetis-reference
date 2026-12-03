#!/usr/bin/env bash
# Run the reference recorder from the mounted toolkit, inside the container.
# Activates the pinned conda environment when it is present, then delegates.
set -euo pipefail

if [[ -f /root/miniconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck source=/dev/null
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate polymetis-local
fi

cd "$(dirname "$0")/.."
exec python -m polyref.cli "$@"
