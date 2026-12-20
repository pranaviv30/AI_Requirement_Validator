$ErrorActionPreference = "Stop"
$BaseUrl = "http://127.0.0.1:5000"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$OutDir = Join-Path $ProjectRoot "reports\port5000"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# Wait up to 180s for /health core_ready
$Ready = $false
for ($i = 0; $i -lt 360; $i++) {
    try {
        $h = Invoke-RestMethod -Uri "$BaseUrl/health" -TimeoutSec 2
        if ($h.core_ready) { $Ready = $true; break }
    } catch {}
    Start-Sleep -Milliseconds 500
}
if (-not $Ready) {
    Write-Error "Server on $BaseUrl did not become core_ready within 180s."
    exit 1
}

# Save /version and /health
Invoke-WebRequest -Uri "$BaseUrl/version" -UseBasicParsing -OutFile (Join-Path $OutDir "version.json")
Invoke-WebRequest -Uri "$BaseUrl/health" -UseBasicParsing -OutFile (Join-Path $OutDir "health.json")

# Login with WebSession
$LoginPage = Invoke-WebRequest -Uri "$BaseUrl/login" -SessionVariable WebSess -UseBasicParsing
if ($LoginPage.Content -match 'name="csrf_token" value="([^"]+)"') {
    $Csrf = $Matches[1]
} else {
    Write-Error "Could not extract CSRF token from /login"
    exit 1
}
if (-not $env:REQVERIFY_ADMIN_USER -or -not $env:REQVERIFY_ADMIN_PASSWORD) {
    Write-Error "Set REQVERIFY_ADMIN_USER and REQVERIFY_ADMIN_PASSWORD before running this script."
    exit 1
}
$null = Invoke-WebRequest -Uri "$BaseUrl/login" -Method Post -WebSession $WebSess -Body @{
    username   = $env:REQVERIFY_ADMIN_USER
    password   = $env:REQVERIFY_ADMIN_PASSWORD
    csrf_token = $Csrf
} -UseBasicParsing

# Submit the two Part 5 test requirements
$Req1 = "The system shall respond within 0 seconds."
$Req2 = "The system shall respond within 2 seconds."
$PostResp = Invoke-RestMethod -Uri "$BaseUrl/analyze" -Method Post -WebSession $WebSess -Headers @{
    "X-Requested-With" = "XMLHttpRequest"
} -Body @{
    requirements = "$Req1`n$Req2"
    async        = "1"
}
$JobId = $PostResp.job_id
if (-not $JobId) {
    Write-Error "No job_id returned from /analyze"
    exit 1
}

for ($i = 0; $i -lt 120; $i++) {
    $Job = Invoke-RestMethod -Uri "$BaseUrl/api/v1/jobs/$JobId" -WebSession $WebSess
    if ($Job.status -eq "completed" -or $Job.status -eq "failed") { break }
    Start-Sleep -Milliseconds 250
}
if ($Job.status -ne "completed") {
    Write-Error "Analysis job did not complete: $($Job.error)"
    exit 1
}

$Routes = @(
    @{ Name = "dashboard"; Path = "/dashboard" },
    @{ Name = "analyze"; Path = "/analyze" },
    @{ Name = "results"; Path = "/results" },
    @{ Name = "duplicates"; Path = "/duplicates" },
    @{ Name = "conflicts"; Path = "/conflicts" },
    @{ Name = "rewrites"; Path = "/rewrites" },
    @{ Name = "traceability"; Path = "/traceability" },
    @{ Name = "reports"; Path = "/reports" },
    @{ Name = "report_preview"; Path = "/reports/preview" }
)

foreach ($r in $Routes) {
    $resp = Invoke-WebRequest -Uri ($BaseUrl + $r.Path) -WebSession $WebSess -UseBasicParsing
    $outFile = Join-Path $OutDir ($r.Name + ".html")
    $resp.Content | Set-Content -Path $outFile -Encoding UTF8
}

$DocxFile = Join-Path $OutDir "requirements-report.docx"
$DocxResp = Invoke-WebRequest -Uri "$BaseUrl/reports/docx" -WebSession $WebSess -OutFile $DocxFile -PassThru -UseBasicParsing

# Run Part 9 banned-term check on all saved HTML files and the .docx
$PyExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
& $PyExe -c "
import re, sys
from pathlib import Path
from docx import Document

out_dir = Path(r'$OutDir')
req1 = 'The system shall respond within 0 seconds.'
req2 = 'The system shall respond within 2 seconds.'

banned_whole = [
    'grade', 'batch', 'penalt', 'point', 'pts', 'formula', 'rule', 'rule-based',
    'nli', 'model', 'cosine', 'embedding', 'spacy', 'lemma', 'jaccard', 'threshold',
    'deterministic', 'placeholder-based', 'heuristic', 'pipeline', 'engine',
    'automated check', 'accept', 'reject', 'pair', 'coverage', 'not applicable',
    'ocr', 'technical details', 'evidence', 'elapsed', 'severity', 'high',
    'confirmed', 'loading models', 'load times', 'review state', 'advanced',
]
banned_sub = ['tst-', 'amb-', 'com-', 'ato-', 'conflicts_with', 'rewritten_from']

def scan(txt):
    cleaned = txt.replace(req1, '').replace(req2, '')
    low = cleaned.lower()
    hits = []
    for w in banned_whole:
        if re.search(rf'\b{re.escape(w)}\b', low):
            hits.append(w)
    for s in banned_sub:
        if s in low:
            hits.append(s)
    return hits

failed = False
for html in sorted(out_dir.glob('*.html')):
    txt = html.read_text(encoding='utf-8', errors='ignore')
    hits = scan(txt)
    if hits:
        failed = True
    print(f'{html.name}: status=200 banned_hits={hits}')

doc = Document(out_dir / 'requirements-report.docx')
doc_txt = '\n'.join(p.text for p in doc.paragraphs) + '\n' + '\n'.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
doc_hits = scan(doc_txt)
if doc_hits:
    failed = True
print(f'requirements-report.docx: status=200 banned_hits={doc_hits}')
sys.exit(1 if failed else 0)
"
if ($LASTEXITCODE -ne 0) { exit 1 }
