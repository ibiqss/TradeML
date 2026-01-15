@echo off
echo Starting TradeBOTU Dashboard...
echo.
echo Dashboard will open in your browser at http://localhost:8501
echo Press Ctrl+C to stop
echo.
streamlit run dashboard/app.py --server.port 8501
