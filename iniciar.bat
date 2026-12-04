@echo off
rem Abre el medidor de marmoleo en el navegador. Cerrar esta ventana detiene la app.
cd /d "%~dp0"
start "" cmd /c "timeout /t 4 >nul & start http://localhost:8501"
python -m streamlit run app.py
pause
