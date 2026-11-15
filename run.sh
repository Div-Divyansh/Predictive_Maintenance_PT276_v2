#!/usr/bin/env bash
echo "========================================================"
echo "  Predictive Maintenance System for Data Centre Servers"
echo "  Project ID: PT276 (School of CSE, IILM University)"
echo "========================================================"
echo ""
echo "Starting dashboard web server and ML prediction engine..."
echo "Open http://localhost:8000 in your browser"
python3 dashboard.py --replay || python dashboard.py --replay
