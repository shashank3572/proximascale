# Render a .docx to PDF with Word automation, with a watchdog: if Word does not
# finish within $TimeoutSec, only the Word automation instance started by this
# script (/Automation, created after the script started) is killed.
#   powershell -File render_pdf.ps1 <in.docx> <out.pdf> [timeoutSec]
param([string]$In, [string]$Out, [int]$TimeoutSec = 180)
$start = Get-Date
$job = Start-Job -ArgumentList $In, $Out -ScriptBlock {
    param($In, $Out)
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    try { $word.AutomationSecurity = 3 } catch {}
    try {
        $t0 = Get-Date
        $doc = $word.Documents.Open($In, $false, $true, $false)
        $opened = ((Get-Date) - $t0).TotalSeconds
        $pages = $doc.ComputeStatistics(2)
        $doc.SaveAs2($Out, 17)
        $doc.Close($false)
        "opened in {0:N1} s; pages {1}; pdf written in {2:N1} s total" -f $opened, $pages, ((Get-Date) - $t0).TotalSeconds
    } finally {
        $word.Quit()
        [System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
    }
}
if (Wait-Job $job -Timeout $TimeoutSec) {
    Receive-Job $job
} else {
    "TIMEOUT after $TimeoutSec s"
    Get-CimInstance Win32_Process -Filter "Name = 'WINWORD.EXE'" |
        Where-Object { $_.CommandLine -match '/Automation' -and $_.CreationDate -ge $start } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false; "killed automation Word pid $($_.ProcessId)" }
    Stop-Job $job
}
Remove-Job $job -Force
if (Test-Path $Out) { Get-Item $Out | ForEach-Object { "{0}  {1:N0} bytes" -f $_.FullName, $_.Length } }
