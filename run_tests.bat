@echo off
cd /d C:\Users\ADS-Admin\AppData\Local\Temp\build-battery-arbitrage-sim\battery-arbitrage-sim
set PYTHONPATH=src
python -m pytest tests/ -v --tb=short
pause
