#!/bin/bash
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_TAR="${1:-llm-routing-deploy.tar.gz}"
if [[ "$OUTPUT_TAR" != /* ]]; then
    OUTPUT_TAR="$(pwd)/$OUTPUT_TAR"
fi

cd "$WORKDIR"
echo "📦 Packaging minimal release deployment bundle -> ${OUTPUT_TAR}..."

# Stamp release version tag into .release_version bundle manifest
RELEASE_VER="${REF_NAME:-${GITHUB_REF_NAME:-$(git describe --tags --abbrev=0 2>/dev/null || echo "latest")}}"
echo "$RELEASE_VER" > .release_version
trap 'rm -f .release_version' EXIT
echo "   Release version stamp: ${RELEASE_VER}"

tar -czf "$OUTPUT_TAR" \
    start-stack.sh \
    quadlets \
    pod.yaml \
    litellm/config.yaml \
    litellm/entrypoint.py \
    router/config.yaml \
    router/aaii_paid_scores.json \
    scripts/backup.sh \
    scripts/litellm_secrets.py \
    scripts/langfuse_read_auth.py \
    scripts/efficiency_scorecard.py \
    scripts/sync_openrouter_pareto_allowlist.py \
    scripts/score_trajectories_raven.py \
    .release_version \
    README.md

rm -f .release_version

echo "✓ Deployment bundle created: ${OUTPUT_TAR} ($(du -h "$OUTPUT_TAR" | cut -f1))"
