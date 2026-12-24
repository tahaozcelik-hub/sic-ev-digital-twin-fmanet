# Reads the benchmark output of the board until the line DONE (or a timeout). Usage: read_serial.ps1 -Port COM3 -Out log.txt [-Cmd r|q]
param([string]$Port = "COM3", [string]$Out = "", [int]$TimeoutS = 600, [string]$Cmd = "r")
$sp = New-Object System.IO.Ports.SerialPort $Port, 115200, ([System.IO.Ports.Parity]::None), 8, ([System.IO.Ports.StopBits]::One)
$sp.ReadTimeout = 1000; $sp.DtrEnable = $true; $sp.RtsEnable = $false
$sp.Open()
Start-Sleep -Milliseconds 800; $sp.DiscardInBuffer(); $sp.Write($Cmd)
$t0 = Get-Date; $lines = New-Object System.Collections.Generic.List[string]; $done = $false
while (-not $done -and ((Get-Date) - $t0).TotalSeconds -lt $TimeoutS) {
    try { $l = $sp.ReadLine().Trim(); if ($l.Length -gt 0) { $lines.Add($l); Write-Output $l; if ($l -eq "DONE") { $done = $true } } } catch [System.TimeoutException] { }
}
$sp.Close()
if ($Out -ne "") { $lines | Out-File -FilePath $Out -Encoding utf8 }
if (-not $done) { Write-Output "TIMEOUT" }
