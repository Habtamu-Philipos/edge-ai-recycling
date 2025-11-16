Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned -Force; `
py -m pip install --upgrade pip --quiet; `
py -m pip install tensorflow opencv-python pillow matplotlib scikit-learn pandas requests --quiet; `
Write-Host "Setting up Task 1..." -ForegroundColor Cyan; `
Set-Location task1_edge_ai; `
py download_dataset.py; `
py src/train.py; `
py src/convert_to_tflite.py; `
py src/infer.py; `
Set-Location ..; `
Write-Host "Setting up Task 2..." -ForegroundColor Cyan; `
Set-Location task2_iot_agriculture/ai_model; `
py train_yield.py; `
Set-Location ../..; `
py task2_iot_agriculture/simulation.py; `
Write-Host "`nALL DONE! Ready to push to GitHub." -ForegroundColor Green