Push-Location -LiteralPath $PSScriptRoot
try {
    .venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501
} finally {
    Pop-Location
}
