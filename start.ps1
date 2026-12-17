param([switch]$Pipeline, [switch]$List, [switch]$Iteration4)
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
$omo = Get-Content -LiteralPath .omo/omo.jsonc -Raw -Encoding UTF8 | ConvertFrom-Json
$orchestrator = $omo.'[opencode]'.agents.sisyphus.models[0]
if ($orchestrator -notmatch '^aitunnel/([^/]+)$') { throw "Invalid Sisyphus model" }
$modelId = $Matches[1]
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
        foreach ($id in @($modelId, "qwen3.7-flash")) {
            if ($catalog.data.id -contains $id) { Write-Host "AI Tunnel: $id listed" }
            else { Write-Warning "Model missing from catalog: $id" }
        }
    } catch {
        if ($_.Exception.Response -and [int]$_.Exception.Response.StatusCode -eq 401) { throw "AI Tunnel rejected the key (401)." }
        Write-Warning "Could not verify the model catalog. Check the first response."
    }
    if ($Pipeline) { python scripts/pipeline.py }
    elseif ($Iteration4) {
        opencode --model $orchestrator --agent "Sisyphus - ultraworker" --prompt "LAB3-4. Read PROMPT-4.md and AGENTS.md. I authorize iteration 4 after stopped iteration 3. Follow PROMPT-4.md exactly. Respond in Russian."
    }
    else { opencode --model $orchestrator }
    $code = $LASTEXITCODE
} finally {
    $env:AITUNNEL_API_KEY = $previousKey
}
exit $code
