#!/usr/bin/env bash
# Step 9.2-9.3 on the server: run the weekly drift + performance (+ Phase 10 shadow) jobs.
#
#   bash monitoring-jobs.sh                  # run now (from /srv/fraud-detection)
#
# Weekly, from the deploy user's crontab (crontab -e), Mondays 06:00 server time:
#   0 6 * * 1  bash /srv/fraud-detection/monitoring-jobs.sh >> /srv/fraud-detection/monitoring-jobs.log 2>&1
#
# Runs a one-off container of the API image that is deployed right now (.deployed_sha),
# so the job code always matches the serving code. The drift reference
# (reference/reference.parquet, built on a laptop with `python -m fraud.monitoring.reference`
# and copied here with scp) is mounted read-only. Results go to the monitoring_reports
# table; Prometheus alerts if a report is missing or stale.
set -euo pipefail
cd "$(dirname "$0")"

sha=$(cat .deployed_sha 2>/dev/null || true)
if [[ -z "$sha" ]]; then
	echo "no .deployed_sha: deploy first (deploy.sh)" >&2
	exit 1
fi
if [[ ! -f reference/reference.parquet ]]; then
	echo "missing reference/reference.parquet (see docs/monitoring.md)" >&2
	exit 1
fi

echo "== $(date -u +%FT%TZ) monitoring jobs, image $sha"
IMAGE_TAG="$sha" docker compose -f docker-compose.prod.yml run --rm --no-deps \
	-v "$PWD/reference:/app/reference:ro" \
	api python -m fraud.monitoring.jobs all --reference /app/reference/reference.parquet

# Phase 10: while a shadow model runs (SHADOW_MODEL_ALIAS set in .env), compare it too.
if grep -Eq '^SHADOW_MODEL_ALIAS=.+' .env 2>/dev/null; then
	IMAGE_TAG="$sha" docker compose -f docker-compose.prod.yml run --rm --no-deps \
		api python -m fraud.monitoring.jobs shadow
fi
