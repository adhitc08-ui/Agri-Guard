param([Parameter(Mandatory)][uri]$ApiUrl,[Parameter(Mandatory)][string]$ApplicationId)
$ErrorActionPreference = 'Stop'
if ($ApiUrl.Scheme -ne 'https' -or !$ApiUrl.Host -or $ApiUrl.Host.EndsWith('.invalid') -or $ApiUrl.UserInfo -or $ApiUrl.Query -or $ApiUrl.Fragment) { throw 'Supply your HTTPS API base URL.' }
if ($ApplicationId -notmatch '^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$' -or $ApplicationId.StartsWith('com.example.')) {throw 'Choose a unique Android application ID.'}
if (!(Test-Path android/key.properties)) {throw 'Configure android/key.properties first.'}
$previous = $env:ORG_GRADLE_PROJECT_agriguardId
try {
    $env:ORG_GRADLE_PROJECT_agriguardId = $ApplicationId
    $endpoint = $ApiUrl.AbsoluteUri.TrimEnd('/')
    flutter build appbundle --release "--dart-define=AGRIGUARD_API_URL=$endpoint"
    if ($LASTEXITCODE -ne 0) {throw 'Release build failed.'}
} finally {
    $env:ORG_GRADLE_PROJECT_agriguardId = $previous
}
