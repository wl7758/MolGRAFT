<#
.SYNOPSIS
Creates and verifies the tested MolGRAFT Conda environment.

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_environment.ps1

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_environment.ps1 -ComputePlatform cpu -Recreate

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_environment.ps1 -DryRun
#>
[CmdletBinding()]
param(
    [string]$EnvironmentName = "molgraft",
    [ValidateSet("auto", "cpu", "cu126", "cu130", "cu132")]
    [string]$ComputePlatform = "auto",
    [string]$TorchVersion = "2.12.1",
    [switch]$Recreate,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )

    Write-Host ("> " + $Executable + " " + ($Arguments -join " ")) -ForegroundColor Cyan
    if ($DryRun) {
        return
    }

    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Executable $($Arguments -join ' ')"
    }
}

$condaCommand = Get-Command conda -ErrorAction SilentlyContinue
if (-not $condaCommand) {
    throw "Conda was not found. Install Miniconda/Anaconda and reopen PowerShell."
}
$conda = "conda"

if ($ComputePlatform -eq "auto") {
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $ComputePlatform = "cu130"
    }
    else {
        $ComputePlatform = "cpu"
    }
}

$torchIndexUrl = "https://download.pytorch.org/whl/$ComputePlatform"
Write-Host "Repository       : $RepoRoot"
Write-Host "Conda environment: $EnvironmentName"
Write-Host "Compute platform : $ComputePlatform"
Write-Host "PyTorch          : $TorchVersion"

Push-Location $RepoRoot
try {
    $environmentExists = $false
    if (-not $DryRun) {
        $envList = (& $conda env list --json | ConvertFrom-Json).envs
        $environmentExists = @($envList | Where-Object {
                (Split-Path $_ -Leaf) -eq $EnvironmentName
            }).Count -gt 0
    }

    if ($Recreate -and $environmentExists) {
        Invoke-Checked $conda @("env", "remove", "--name", $EnvironmentName, "--yes")
        $environmentExists = $false
    }

    if (-not $environmentExists) {
        Invoke-Checked $conda @(
            "env", "create",
            "--name", $EnvironmentName,
            "--file", "environment.yml",
            "--yes"
        )
    }
    else {
        Write-Host "Reusing existing environment '$EnvironmentName'. Use -Recreate for a clean rebuild."
    }

    Invoke-Checked $conda @(
        "run", "--name", $EnvironmentName,
        "python", "-m", "pip", "install", "--upgrade",
        "torch==$TorchVersion",
        "--index-url", $torchIndexUrl
    )

    Invoke-Checked $conda @(
        "run", "--name", $EnvironmentName,
        "python", "-m", "pip", "install", "--upgrade",
        "--requirement", "requirements-tested.txt"
    )

    $verifyCode = @"
import sys
import torch
import torch_geometric
print('python:', sys.version.split()[0])
print('torch:', torch.__version__)
print('pyg:', torch_geometric.__version__)
print('cuda:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0))
elif '$ComputePlatform' -ne 'cpu':
    raise SystemExit('CUDA wheel installed but torch.cuda.is_available() is False')
"@
    Invoke-Checked $conda @(
        "run", "--name", $EnvironmentName,
        "python", "-c", $verifyCode
    )
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "Environment setup completed." -ForegroundColor Green
Write-Host "Activate it with: conda activate $EnvironmentName"
