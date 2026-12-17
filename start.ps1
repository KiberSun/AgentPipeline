param([switch]$Pipeline, [switch]$List)
$ErrorActionPreference="Stop"
Set-Location $PSScriptRoot
$env:XDG_DATA_HOME="$pwd/.local/data"
$env:XDG_CONFIG_HOME="$pwd/.local/config"
$env:XDG_CACHE_HOME="$pwd/.local/cache"
$env:XDG_STATE_HOME="$pwd/.local/state"
$gitRoot="$HOME\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\git"
if (!(Get-Command git -ErrorAction SilentlyContinue)) { $env:Path+=";$gitRoot\cmd" }
$env:Path="$pwd\.local\package\bin;$env:Path"
if (!(Get-Command opencode -ErrorAction SilentlyContinue)) { throw "Install OpenCode CLI first" }
if ($List) { opencode agent list; exit $LASTEXITCODE }
$previousKey = $env:AITUNNEL_API_KEY
try {
    if (!$env:AITUNNEL_API_KEY) {
        $secret = Read-Host "AI Tunnel API key (hidden, this session only)" -AsSecureString
        $env:AITUNNEL_API_KEY = [System.Net.NetworkCredential]::new("", $secret).Password.Trim()
        $secret.Dispose()
    }
    if (!$env:AITUNNEL_API_KEY) { throw "Missing AI Tunnel key" }
    try {
        $catalog = Invoke-RestMethod -Uri "https://api.aitunnel.ru/v1/models" -Headers @{Authorization="Bearer $env:AITUNNEL_API_KEY"} -TimeoutSec 15 -MaximumRedirection 0
        if ($catalog.data.id -contains "qwen3.7-flash") { Write-Host "AI Tunnel: qwen3.7-flash listed" }
        else { Write-Warning "Model not listed. Check access to qwen3.7-flash." }
    } catch {
        if ($_.Exception.Response -and [int]$_.Exception.Response.StatusCode -eq 401) { throw "AI Tunnel rejected the key (401)." }
        Write-Warning "Could not verify the model catalog. Check the first response."
    }
    if ($Pipeline) { python scripts/pipeline.py }
    else { opencode --model aitunnel/qwen3.7-flash }
    $code = $LASTEXITCODE
} finally {
    $env:AITUNNEL_API_KEY = $previousKey
}
exit $code
