#!/bin/bash
set -euo pipefail
# Dev environment setup — creates a Python 3.15 uv venv matching CI (.github/workflows/test.yml)
# Usage: ./scripts/dev-setup.sh [--with-playwright]

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"

if ! command -v uv >/dev/null 2>&1; then
    echo "❌ Error: 'uv' is required (https://docs.astral.sh/uv/)." >&2
    exit 1
fi

PYTHON_VERSION="${PYTHON_VERSION:-3.15}"
VENV_DIR="${WORKDIR}/.venv"

echo "Creating/updating uv venv at ${VENV_DIR} (Python ${PYTHON_VERSION})..."
uv venv "$VENV_DIR" --python "$PYTHON_VERSION" --allow-existing

echo "Installing runtime, lint, type-check, and test dependencies..."
uv pip install --python "${VENV_DIR}/bin/python" --compile-bytecode \
    -e ".[dev]" \
    httpx==0.28.1 \
    aiofiles==25.1.0 \
    python-multipart \
    coverage

if [ "${1:-}" = "--with-playwright" ]; then
    echo "Installing Chromium for Playwright dashboard tests..."
    "${VENV_DIR}/bin/playwright" install chromium
fi

echo ""
echo "Dev venv ready. Activate with:"
echo "  source .venv/bin/activate"
echo ""
echo "Run CI-parity checks with:"
echo "  ruff check . && ruff format --check . && mypy"
echo "  CONFIG_PATH=router/config.yaml PYTHONPATH=.:scripts COVERAGE_CORE=sysmon pytest --cov=router --cov-branch --cov-fail-under=100"
