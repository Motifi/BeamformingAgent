param(
    [Parameter(Position=0)]
    [ValidateSet('score','solve')]
    [string]$Action = 'score',
    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$ExtraArgs
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).ProviderPath
$python = Join-Path $root '.research/rt-env/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = (Get-Command python -ErrorAction Stop).Source }
Push-Location -LiteralPath $root
try {
    & $python -B -m d2d_beamforming $Action @ExtraArgs
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
