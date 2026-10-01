$ErrorActionPreference='Stop'
$env:REFERENCE_RELEASE_ID='reference-shadow-20260913v44'
$env:REFERENCE_ARCHIVE_SHA256='8926b0945a52694fcdb6551be6ebe2dc2c895f43be73988964af12febaa6ed7a'
$env:REFERENCE_MANIFEST_SHA256='0603640bd7910ad409d4b0c9067b7b71367411ff463f85dd2ccf07e2d53e34b8'
& (Join-Path $PSScriptRoot 'push_and_start_reference_shadow_v43.ps1')
if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
