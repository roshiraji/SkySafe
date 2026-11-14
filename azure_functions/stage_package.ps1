# Copy the existing OpenSky client into this folder so an Azure publish
# includes it. Azure deploys only azure_functions/, not the repository root.
$ErrorActionPreference = "Stop"

$functionRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent $functionRoot
$source = Join-Path $repoRoot "src\ingestion"
$destinationRoot = Join-Path $functionRoot "vendor\src"
$destination = Join-Path $destinationRoot "ingestion"

if (-not (Test-Path (Join-Path $source "opensky_client.py"))) {
    throw "Could not find src\ingestion\opensky_client.py under $repoRoot"
}

if (Test-Path $destinationRoot) {
    Remove-Item $destinationRoot -Recurse -Force
}

New-Item -ItemType Directory -Path $destination -Force | Out-Null
Copy-Item (Join-Path $source "opensky_client.py") (Join-Path $destination "opensky_client.py")
Copy-Item (Join-Path $source "__init__.py") (Join-Path $destination "__init__.py")
Set-Content -Path (Join-Path $destinationRoot "__init__.py") -Value "" -Encoding utf8

Write-Host "Staged OpenSky client at $destination"
