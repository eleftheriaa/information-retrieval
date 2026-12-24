#!/usr/bin/env bash

set -e  # stop on error

echo "🚀 Starting project setup..."

# -----------------------------
# 1. Check uv
# -----------------------------
if ! command -v uv &> /dev/null; then
  echo "❌ uv is not installed."
  echo "👉 Install it from: https://docs.astral.sh/uv/getting-started/installation/"
  exit 1
fi

echo "✅ uv found"

# -----------------------------
# 2. Backend setup
# -----------------------------
echo "📦 Installing backend dependencies..."
cd backend

uv sync

# Optional but recommended
uv pip install -e .

# -----------------------------
# 3. Check index_data
# -----------------------------
if [ ! -d "index_data" ]; then
  echo "⚠️  index_data folder not found!"
  echo "👉 Download index files from Google Drive and place them inside backend/index_data"
  echo "👉 See README for details"
else
  echo "✅ index_data found"
fi

# -----------------------------
# 4. Run server
# -----------------------------
echo "🔥 Starting FastAPI server..."
uv run uvicorn backend.entrypoints.asgi:app --reload
