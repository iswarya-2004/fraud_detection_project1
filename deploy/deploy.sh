#!/usr/bin/env bash
# Step 8.3: deploy one Git SHA on the server, verify it, roll back automatically on failure.
#
#   bash deploy.sh <git-sha>     deploy that version (images must exist in the registry)
#   bash deploy.sh rollback      go back to the version that ran before the current one
#   bash deploy.sh status        what is running, what would a rollback restore
#
# Run on the server, in the folder that holds docker-compose.prod.yml, Caddyfile and .env.
# CD (.github/workflows/deploy.yml) runs it over SSH; you can run it by hand too.
#
# A deploy is "good" only if, after the switch:
#   1. every container is up and passes its health check (docker compose --wait),
#   2. /health/ready says the model is loaded and the database reachable (through Caddy),
#   3. one real POST /v1/predict returns a score (through Caddy, with an API key).
# Otherwise the previously running SHA is started again and the script exits non-zero.
#
# Rollback restores CODE, not the database schema: see docs/deployment.md
# ("Rollback and database migrations") before deploying a change with a new migration.

set -Eeuo pipefail

cd "$(dirname "$0")"
COMPOSE=(docker compose -f docker-compose.prod.yml)
CURRENT_FILE=.deployed_sha
PREVIOUS_FILE=.previous_sha

# Knobs for testing the script away from a real server (docs/deployment.md, rehearsal).
SKIP_PULL="${SKIP_PULL:-0}"             # 1 = use images already on this machine
CURL_INSECURE="${CURL_INSECURE:-0}"     # 1 = accept Caddy's local self-signed certificate
READY_TIMEOUT_S="${READY_TIMEOUT_S:-120}"

log() { printf '%s [deploy] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { log "ERROR: $*"; exit 1; }

env_value() {  # read KEY from .env without executing it (values may contain '$')
	local line
	line=$(grep -E "^$1=" .env | tail -n1 || true)
	line="${line#*=}"
	line="${line%\'}"; line="${line#\'}"
	line="${line%\"}"; line="${line#\"}"
	printf '%s' "$line"
}

[[ -f .env ]] || die ".env not found in $(pwd) (see deploy/.env.prod.example)"
[[ -f docker-compose.prod.yml && -f Caddyfile ]] || die "docker-compose.prod.yml / Caddyfile missing"

SITE=$(env_value SITE_ADDRESS)
HTTPS_PORT=$(env_value HTTPS_PORT); HTTPS_PORT="${HTTPS_PORT:-443}"
CHECK_URL="https://${SITE}"
[[ "$HTTPS_PORT" != 443 ]] && CHECK_URL="${CHECK_URL}:${HTTPS_PORT}"
# Check through Caddy on THIS machine (no trip through public DNS): --resolve pins the
# site name to 127.0.0.1 while keeping the real hostname for the TLS certificate check.
CURL=(curl -sS --max-time 15 --resolve "${SITE}:${HTTPS_PORT}:127.0.0.1")
[[ "$CURL_INSECURE" == 1 ]] && CURL+=(-k)

current() { cat "$CURRENT_FILE" 2>/dev/null || true; }
previous() { cat "$PREVIOUS_FILE" 2>/dev/null || true; }

start() {  # start (or switch to) one SHA
	local sha=$1
	log "starting ${sha}"
	IMAGE_TAG="$sha" "${COMPOSE[@]}" up -d --remove-orphans --wait --wait-timeout 300
}

verify() {
	local api_key ready="" deadline status
	api_key=$(env_value API_KEYS); api_key="${api_key%%,*}"
	deadline=$((SECONDS + READY_TIMEOUT_S))
	log "verifying via ${CHECK_URL}"
	until ready=$("${CURL[@]}" -f "${CHECK_URL}/health/ready" 2>/dev/null); do
		if ((SECONDS > deadline)); then
			log "not ready after ${READY_TIMEOUT_S}s: $("${CURL[@]}" "${CHECK_URL}/health/ready" 2>&1 || true)"
			return 1
		fi
		sleep 3
	done
	log "ready: ${ready}"

	status=$("${CURL[@]}" -o /dev/null -w '%{http_code}' \
		-H "X-API-Key: ${api_key}" -H 'Content-Type: application/json' \
		-d "{\"cc_num\": \"4000000000000002\", \"trans_time\": \"$(date -u +%Y-%m-%dT%H:%M:%S)\",
		     \"amount\": 1.00, \"merchant\": \"deploy-smoke-test\", \"category\": \"misc_net\",
		     \"lat\": 40.0, \"long\": -75.0, \"merch_lat\": 40.0, \"merch_long\": -75.0,
		     \"dob\": \"1990-01-01\"}" \
		"${CHECK_URL}/v1/predict") || status="000"
	[[ "$status" == 200 ]] || { log "predict returned HTTP ${status}"; return 1; }
	log "predict OK"
}

deploy() {
	local sha=$1 before
	[[ "$sha" =~ ^[0-9a-zA-Z._-]{1,128}$ ]] || die "not a valid image tag: '$sha'"
	before=$(current)
	if [[ "$sha" == "$before" ]]; then log "${sha} is already deployed; verifying only"; verify; return; fi

	if [[ "$SKIP_PULL" != 1 ]]; then
		log "pulling ${sha}"
		# A failed pull changes nothing: the running version keeps serving.
		IMAGE_TAG="$sha" "${COMPOSE[@]}" pull --quiet || die "pull failed; nothing changed"
	fi

	if start "$sha" && verify; then
		[[ -n "$before" ]] && echo "$before" > "$PREVIOUS_FILE"
		echo "$sha" > "$CURRENT_FILE"
		log "DEPLOYED ${sha} (rollback target: ${before:-none})"
		docker image prune -f > /dev/null  # dangling layers only; tagged SHAs stay for rollback
		return 0
	fi

	log "DEPLOY FAILED for ${sha}"
	IMAGE_TAG="$sha" "${COMPOSE[@]}" ps || true
	IMAGE_TAG="$sha" "${COMPOSE[@]}" logs --tail 40 api || true
	if [[ -z "$before" ]]; then
		die "first deploy failed and there is nothing to roll back to"
	fi
	log "ROLLING BACK to ${before}"
	if start "$before" && verify; then
		log "rolled back to ${before}; still serving the old version"
	else
		log "ROLLBACK ALSO FAILED: manual action needed (docs/deployment.md, runbook)"
	fi
	exit 1
}

exec 9> .deploy.lock
if command -v flock > /dev/null; then  # always present on Ubuntu (util-linux)
	flock -n 9 || die "another deploy is running"
fi

case "${1:-}" in
	status)
		echo "deployed: $(current || true)"
		echo "rollback target: $(previous || true)"
		IMAGE_TAG="$(current)" "${COMPOSE[@]}" ps
		;;
	rollback)
		target=$(previous)
		[[ -n "$target" ]] || die "no previous version recorded"
		deploy "$target"  # records the version it replaced, so a second rollback goes forward
		;;
	"" | -h | --help)
		sed -n "2,8p" "$0"
		;;
	*)
		deploy "$1"
		;;
esac
