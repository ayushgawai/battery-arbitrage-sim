#!/bin/bash
cd /c/Users/ADS-Admin/AppData/Local/Temp/build-battery-arbitrage-sim/battery-arbitrage-sim
PYTHONPATH=src python -m pytest tests/ -v --tb=short
