#!/bin/bash
# Build script for ModelRadar
# Linux/macOS

set -e

echo "Building ModelRadar..."

# Install uv if not available
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.local/bin/env 2>/dev/null || true
fi

# Create virtual environment
uv venv .venv
source .venv/bin/activate

# Install dependencies
uv sync

# Run tests
echo "Running tests..."
pytest tests/ -v

# Build distribution
echo "Building distribution..."
uv build

echo "Build complete! Distribution in dist/"
