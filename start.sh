#!/bin/bash
# ============================================================
# Hybrid Industrial Time Series Anomaly Detection System
# Quick Start Script
# ============================================================

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║   Hybrid Industrial Time Series Anomaly Detection System    ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# --- Check venv ---
if [ ! -f ".venv/bin/python" ]; then
  echo "❌ Virtual environment not found at .venv/"
  echo "   Run: python3 -m venv .venv && .venv/bin/pip install -r backend/requirements.txt"
  exit 1
fi

# --- Kill any existing backend/frontend on the same ports ---
fuser -k 8000/tcp 2>/dev/null || true
fuser -k 5173/tcp 2>/dev/null || true
sleep 1

echo "🔧 Starting backend (FastAPI + SQLite)..."
PYTHONPATH="$PROJECT_DIR:$PROJECT_DIR/backend" \
  .venv/bin/uvicorn app.main:create_app \
  --factory \
  --host 0.0.0.0 \
  --port 8000 \
  --app-dir backend \
  --reload \
  > /tmp/tsad_backend.log 2>&1 &
BACKEND_PID=$!

echo "   Backend PID: $BACKEND_PID"
echo "   Log: /tmp/tsad_backend.log"

# Wait for backend to be ready
echo "   Waiting for backend..."
for i in $(seq 1 15); do
  sleep 1
  if curl -s http://localhost:8000/api/health > /dev/null 2>&1; then
    echo "   ✅ Backend ready at http://localhost:8000"
    break
  fi
  if [ $i -eq 15 ]; then
    echo "   ❌ Backend failed to start. Check /tmp/tsad_backend.log"
    exit 1
  fi
done

echo ""
echo "🎨 Starting frontend (Vite + React)..."
cd frontend
npm run dev -- --host 0.0.0.0 --port 5173 > /tmp/tsad_frontend.log 2>&1 &
FRONTEND_PID=$!
cd ..

echo "   Frontend PID: $FRONTEND_PID"
echo "   Log: /tmp/tsad_frontend.log"

sleep 2

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║                     System Running!                        ║"
echo "╠══════════════════════════════════════════════════════════════╣"
echo "║  🌐 Frontend:     http://localhost:5173                     ║"
echo "║  🔌 Backend API:  http://localhost:8000                     ║"
echo "║  📖 API Docs:     http://localhost:8000/docs                ║"
echo "║                                                              ║"
echo "║  Supported Models:                                           ║"
echo "║    1. Robust Z-Score     (statistical)                       ║"
echo "║    2. Isolation Forest   (unsupervised)                      ║"
echo "║    3. LSTM Autoencoder   (temporal)                          ║"
echo "║    4. USAD               (adversarial multivariate)          ║"
echo "║    5. Random Forest      (supervised, needs labels)          ║"
echo "║    6. LSTM Forecasting   (future sensor prediction)          ║"
echo "║    7. Ensemble           (all models combined)               ║"
echo "║                                                              ║"
echo "║  Press Ctrl+C to stop                                        ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# Keep script running until Ctrl+C
trap "echo ''; echo 'Stopping servers...'; kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit 0" INT TERM
wait
