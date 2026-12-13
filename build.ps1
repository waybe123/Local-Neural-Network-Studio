param([Parameter(Mandatory=$true)][string]$Runtime)
$ErrorActionPreference='Stop'
& "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /platform:x64 /win32icon:studio.ico /out:LocalNeuralNetworkStudio.exe launcher.cs
if ($LASTEXITCODE) {throw "Launcher build failed"}
& "$Runtime\python.exe" pack.py $Runtime
if ($LASTEXITCODE) {throw "Archive build failed"}
(Get-FileHash LocalNeuralNetworkStudio.zip).Hash.ToLower() + '  LocalNeuralNetworkStudio.zip' | Set-Content -Encoding ascii SHA256SUMS.txt
