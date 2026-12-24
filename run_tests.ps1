# Runs every test file in its own process, several at the same time, and reports all results.
param([int]$AtOnce = 4)   # a process needs one gigabyte of memory, and more than three if it uses the GPU
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { $python = 'python' }
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'   # saves about 1.2 GB per process
$logs = Join-Path $env:TEMP 'retinahmf-tests'
New-Item -ItemType Directory -Force $logs | Out-Null

$waiting = [System.Collections.Queue]@(Get-ChildItem tests -Filter 'test_*.py')
$total = $waiting.Count
$running = @()
$failed = 0
while ($waiting.Count -gt 0 -or $running.Count -gt 0) {
    while ($waiting.Count -gt 0 -and $running.Count -lt $AtOnce) {
        $file = $waiting.Dequeue()
        $log = Join-Path $logs "$($file.BaseName).log"
        $arguments = "-m pytest `"tests/$($file.Name)`" -q --no-header --durations=2 -p no:cacheprovider"
        $process = Start-Process $python $arguments -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
        $null = $process.Handle   # keeps ExitCode readable after the process ends
        $running += [pscustomobject]@{ Name = $file.Name; Process = $process; Log = $log }
    }
    Start-Sleep -Milliseconds 300
    $ended = @($running | Where-Object { $_.Process.HasExited })
    $running = @($running | Where-Object { $ended -notcontains $_ })
    foreach ($run in $ended) {
        if ($run.Process.ExitCode -ne 0) {
            $failed++
            Write-Output "FAILED  $($run.Name)"
            Get-Content $run.Log -Tail 60
            Get-Content "$($run.Log).err" -Tail 20
        } else {
            Write-Output "ok      $($run.Name)  $((Get-Content $run.Log -Tail 1))"
        }
    }
}
Write-Output "$($total - $failed) of $total test files passed"
exit $failed
