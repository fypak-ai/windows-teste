$Host.UI.RawUI.WindowTitle = 'GitHub Actions - windows-latest'
Clear-Host
$os = Get-CimInstance Win32_OperatingSystem
$cs = Get-CimInstance Win32_ComputerSystem
$i = ' ' * 56
Write-Host ''
Write-Host "$i GitHub Actions" -ForegroundColor Cyan
Write-Host "$i windows-latest runner" -ForegroundColor Cyan
Write-Host ''
Write-Host "$i $($os.Caption)" -ForegroundColor Green
Write-Host "$i Version $($os.Version)"
Write-Host "$i Host: $env:COMPUTERNAME"
Write-Host "$i Image: $env:ImageOS"
Write-Host "$i CPU: $($cs.NumberOfLogicalProcessors) logical"
Write-Host ("$i RAM: {0:N0} GB" -f ($cs.TotalPhysicalMemory / 1GB))
Write-Host ''
Write-Host "$i Real Windows desktop," -ForegroundColor Yellow
Write-Host "$i driven via CLI/API." -ForegroundColor Yellow
Write-Host ''
