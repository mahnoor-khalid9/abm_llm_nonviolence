#!/bin/bash
# Submit a job script from the checkout root, adding e-mail notifications
# only if NOTIFY_EMAIL is set in .env (so no address is stored in the repo).
#
#   bash slurm/submit.sh slurm/run_unity_8B.slurm [extra sbatch options]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source ./slurm/load_env.sh
mail_args=()
if [[ -n "${NOTIFY_EMAIL:-}" ]]; then
    mail_args=(--mail-type=BEGIN,END,FAIL "--mail-user=${NOTIFY_EMAIL}")
fi
mkdir -p logs
exec sbatch ${mail_args[@]+"${mail_args[@]}"} "$@"
