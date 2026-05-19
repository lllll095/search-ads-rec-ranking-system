$RequiredFiles = @(
    "README.md",
    "main.py",
    "requirements.txt",
    "src\data\preprocess_criteo.py",
    "src\data\ctr_torch_dataset.py",
    "src\features\hash_features.py",
    "src\features\feature_engineering.py",
    "src\models\lr_baseline.py",
    "src\models\lr_hashing_baseline.py",
    "src\models\fm_model.py",
    "src\models\deepfm_model.py",
    "src\training\train_fm.py",
    "src\training\train_deepfm.py",
    "src\evaluation\metrics.py",
    "src\evaluation\compare_experiments.py",
    "src\analysis\analyze_categorical_features.py",
    "src\serving\rank_candidates.py",
    "src\serving\api.py",
    "src\serving\build_rank_request.py",
    "src\serving\api_client.py",
    "src\utils\experiment_logger.py",
    "reports\project_summary.md",
    "reports\interview_script.md",
    "reports\resume_description.md",
    "reports\final_checklist.md"
)

Write-Host "============================================================"
Write-Host "CTR Ranking Project File Check"
Write-Host "============================================================"

$MissingFiles = @()

foreach ($File in $RequiredFiles) {
    if (Test-Path $File) {
        Write-Host "[OK]      $File"
    }
    else {
        Write-Host "[MISSING] $File"
        $MissingFiles += $File
    }
}

Write-Host ""
Write-Host "============================================================"
Write-Host "Summary"
Write-Host "============================================================"

if ($MissingFiles.Count -eq 0) {
    Write-Host "All required files exist."
}
else {
    Write-Host "Missing files:"
    foreach ($File in $MissingFiles) {
        Write-Host " - $File"
    }
}

Write-Host ""
Write-Host "Recommended next commands:"
Write-Host "git status"
Write-Host "git add ."
Write-Host "git commit -m `"Finalize CTR ranking project documentation`""