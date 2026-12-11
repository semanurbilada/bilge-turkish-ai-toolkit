# Windows üzerinde kullanıcıya ait, izole bir Python ortamı kurar.
$ErrorActionPreference = 'Stop'
if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
    throw 'Bu kurucu Windows içindir.'
}
$architecture = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
if ($architecture -ne 'AMD64' -or [Environment]::OSVersion.Version.Major -lt 10) {
    throw 'Windows 10 veya 11 x64 gerekli.'
}
$extra = $env:BILGE_EXTRA
if ($extra -and $extra -notin @('embedding', 'research')) {
    throw 'BILGE_EXTRA değeri embedding veya research olmalı.'
}
$bootstrap = '--bootstrap-only' -in $args
$setupArgs = @($args | Where-Object { $_ -ne '--bootstrap-only' })
$venv = if ($extra) { ".venv-$extra" } else { '.venv' }

function Find-ToolkitPython {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        foreach ($number in @('3.12', '3.13', '3.11', '3.10', '3.14')) {
            $option = "-$number-64"
            try {
                & $launcher.Source $option -c "import struct,sys; sys.exit(struct.calcsize('P') != 8)" 2>$null
                if ($LASTEXITCODE -eq 0) { return @($launcher.Source, $option) }
            } catch { continue }
        }
    }
    $python = Get-Command python.exe -ErrorAction SilentlyContinue
    $locations = @()
    if ($python -and $python.Source -notlike '*WindowsApps*') { $locations += $python.Source }
    if ($env:LOCALAPPDATA) {
        $locations += Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
    }
    foreach ($candidate in $locations) {
        if (Test-Path -LiteralPath $candidate) {
            & $candidate -c "import struct,sys; sys.exit(not( (3,10) <= sys.version_info[:2] < (3,15) and struct.calcsize('P') == 8 ))" 2>$null
            if ($LASTEXITCODE -eq 0) { return @($candidate) }
        }
    }
}

Push-Location -LiteralPath $PSScriptRoot
try {
    $venvPython = Join-Path (Join-Path $PSScriptRoot $venv) 'Scripts\python.exe'
    if ('--dry-run' -in $setupArgs) {
        if (Test-Path -LiteralPath $venvPython) {
            & $venvPython -m bilge_toolkit.cli setup @setupArgs
            exit $LASTEXITCODE
        }
        Write-Host 'Kurulum planı için önce .\install.ps1 --bootstrap-only komutunu çalıştırın.'
        exit 0
    }

    if (-not (Test-Path -LiteralPath $venvPython)) {
        $base = @(Find-ToolkitPython)
        if ($base.Count -eq 0 -and -not [Console]::IsInputRedirected -and (Get-Command winget.exe -ErrorAction SilentlyContinue)) {
            if ((Read-Host 'WinGet ile kullanıcı hesabına Python 3.12 kurulsun mu? [e/H]') -eq 'e') {
                & winget.exe install --id Python.Python.3.12 --exact --source winget --scope user
                if ($LASTEXITCODE -ne 0) { throw 'Python kurulamadı.' }
                $base = @(Find-ToolkitPython)
            }
        }
        if ($base.Count -eq 0) {
            throw 'Python 3.10–3.14 x64 gerekli. https://www.python.org/downloads/windows/'
        }
        $pythonArgs = @($base | Select-Object -Skip 1)
        & ($base[0]) @pythonArgs -m venv $venv
        if ($LASTEXITCODE -ne 0) { throw 'İzole Python ortamı oluşturulamadı.' }
    }
    $fingerprint = (Get-FileHash pyproject.toml -Algorithm SHA256).Hash
    $marker = Join-Path $venv '.bilge-paket'
    $installed = if (Test-Path -LiteralPath $marker) { Get-Content -LiteralPath $marker -Raw } else { '' }
    $ready = $false
    if ($installed.Trim() -eq $fingerprint) {
        try {
            & $venvPython -c 'import bilge_toolkit' 2>$null
            $ready = $LASTEXITCODE -eq 0
        } catch { $ready = $false }
    }
    if (-not $ready) {
        $pipArgs = @('--disable-pip-version-check')
        if ($env:BILGE_WHEELHOUSE) {
            $pipArgs += @('--no-index', '--find-links', $env:BILGE_WHEELHOUSE)
        }
        $package = if ($extra) { ".[$extra]" } else { '.' }
        Write-Host 'Araç takımı izole Python ortamına kuruluyor.'
        & $venvPython -m pip install @pipArgs -e $package
        if ($LASTEXITCODE -ne 0) { throw 'Araç takımı bağımlılıkları kurulamadı.' }
        Set-Content -LiteralPath $marker -Value $fingerprint -Encoding ascii
    }
    if ($bootstrap) {
        Write-Host "Hazır. Komut yolu $venv\Scripts\bilge.exe"
        exit 0
    }
    & $venvPython -m bilge_toolkit.cli setup @setupArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
