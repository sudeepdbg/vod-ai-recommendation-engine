#!/bin/bash
cd "$(dirname "$0")"
echo "Starting VOD Recommendation Engine..."
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
source venv/bin/activate
python3 main.py --serve
