#requires -Version 7.4
# Download only the pinned Windows x64 release. No PATH or profile changes.
$ErrorActionPreference = 'Stop'
if (![OperatingSystem]::IsWindows() -or [Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'X64') {
    throw 'This installer targets Windows x64 only.'
}
$dir = Join-Path $PSScriptRoot '../.runtime'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$exe = Join-Path $dir 'rustingstrata.exe'
$sha = '936f99ac0a8bb0dfaa409909789e60f84eec350db93e9d78d9e7430de6249588'
if (!(Test-Path -LiteralPath $exe)) {
    $temp = Join-Path $dir ([guid]::NewGuid().ToString() + '.part')
    try {
        Invoke-WebRequest 'https://github.com/RustingStudio/RustingStrata/releases/download/v1.8.2/rustingstrata-windows-x86_64.exe' -OutFile $temp
        if ((Get-FileHash -LiteralPath $temp).Hash -ne $sha) { throw 'Release checksum mismatch' }
        [IO.File]::Move($temp, $exe)
    } finally {
        if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp }
    }
}
if ((Get-FileHash -LiteralPath $exe).Hash -ne $sha) { throw 'Unexpected local binary. Inspect .runtime before upgrading.' }
$env:STRATA_BIN = (Resolve-Path -LiteralPath $exe).Path
& $env:STRATA_BIN --version
if ($LASTEXITCODE) { throw 'Could not launch RustingStrata' }
