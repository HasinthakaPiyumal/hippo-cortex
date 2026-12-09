#!/bin/bash
# Setup Stage 1 evaluation environment

set -e

echo "Installing dependencies..."
pip install numpy scipy matplotlib pytest

echo "Creating directories..."
mkdir -p results reports plots comparison

echo "Running demo..."
python scripts/stage1_stats_report.py --demo --out-dir demo_output/

echo "Setup complete! Try:"
echo "  python scripts/stage1_stats_report.py --input results/*.json"
echo "  make -f examples/Makefile all INPUT=results/"
