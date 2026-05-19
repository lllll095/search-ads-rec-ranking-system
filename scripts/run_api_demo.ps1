param(
    [string]$DataPath = "data/raw/criteo/Criteo_1M_with_nans.csv",
    [string]$RequestPath = "reports/ranking/sample_rank_request_auto.json",
    [string]$ResponsePath = "reports/ranking/rank_response.json",
    [int]$NRows = 10000,
    [int]$SampleSize = 50,
    [int]$TopK = 10,
    [string]$ApiUrl = "http://127.0.0.1:8000/rank"
)

Write-Host "============================================================"
Write-Host "CTR Ranking API Demo"
Write-Host "============================================================"

Write-Host ""
Write-Host "[1] Building ranking request JSON..."
python -m src.serving.build_rank_request `
    --data_path $DataPath `
    --nrows $NRows `
    --sample_size $SampleSize `
    --top_k $TopK `
    --output_path $RequestPath

Write-Host ""
Write-Host "[2] Please make sure the FastAPI service is running:"
Write-Host ""
Write-Host "    uvicorn src.serving.api:app --reload --host 127.0.0.1 --port 8000"
Write-Host ""
Write-Host "If the service is already running, press Enter to continue."
Read-Host

Write-Host ""
Write-Host "[3] Calling ranking API..."
python -m src.serving.api_client `
    --api_url $ApiUrl `
    --request_path $RequestPath `
    --output_path $ResponsePath

Write-Host ""
Write-Host "Demo finished."
Write-Host "Request saved to : $RequestPath"
Write-Host "Response saved to: $ResponsePath"