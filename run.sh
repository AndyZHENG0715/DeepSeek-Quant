#!/bin/bash
# DeepSeek Quant — 一键启动
cd "$(dirname "$0")"
if [ ! -d "venv" ]; then
    echo "Creating venv..."
    python3 -m venv venv
    ./venv/Scripts/python.exe -m pip install -r requirements.txt
fi
echo ""
echo "DeepSeek Quant — Starting (full mode + dashboard)..."
echo "Dashboard: http://127.0.0.1:8050"
echo ""
./venv/Scripts/python.exe main.py "$@"
