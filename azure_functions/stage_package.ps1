# Copy the shared SkySafe modules into this folder so an Azure publish
# includes them. Azure deploys only azure_functions/, not the repository root.
$ErrorActionPreference = "Stop"

$functionRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent $functionRoot
$sourceRoot = Join-Path $repoRoot "src"
$destinationRoot = Join-Path $functionRoot "vendor\src"

$packages = @(
    @{ Name = "ingestion"; Files = @("opensky_client.py", "__init__.py") },
    @{ Name = "processing"; Files = @("aircraft_processor.py", "incremental.py", "__init__.py") }
)

foreach ($package in $packages) {
    $packageDir = Join-Path $sourceRoot $package.Name
    foreach ($fileName in $package.Files) {
        $filePath = Join-Path $packageDir $fileName
        if (-not (Test-Path $filePath)) {
            throw "Could not find src\$($package.Name)\$fileName under $repoRoot"
        }
    }
}

if (Test-Path $destinationRoot) {
    Remove-Item $destinationRoot -Recurse -Force
}

New-Item -ItemType Directory -Path $destinationRoot -Force | Out-Null
Set-Content -Path (Join-Path $destinationRoot "__init__.py") -Value "" -Encoding utf8

foreach ($package in $packages) {
    $destination = Join-Path $destinationRoot $package.Name
    New-Item -ItemType Directory -Path $destination -Force | Out-Null
    foreach ($fileName in $package.Files) {
        Copy-Item (Join-Path (Join-Path $sourceRoot $package.Name) $fileName) (Join-Path $destination $fileName)
    }
    Write-Host "Staged src\$($package.Name) at $destination"
}
