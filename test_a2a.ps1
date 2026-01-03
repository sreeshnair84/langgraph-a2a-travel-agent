# PowerShell test script for A2A protocol
$body = @"
{
  "jsonrpc": "2.0",
  "method": "message/send",
  "params": {
    "message": {
      "kind": "message",
      "messageId": "test-msg-001",
      "parts": [
        {
          "kind": "text",
          "text": "What is 100 USD in EUR?"
        }
      ],
      "role": "user"
    }
  },
  "id": "1"
}
"@

Write-Host "Sending request to http://localhost:10000..." -ForegroundColor Cyan
Write-Host "Request body:" -ForegroundColor Yellow
Write-Host $body

try {
    $response = Invoke-RestMethod -Uri "http://localhost:10000" -Method POST -ContentType "application/json" -Body $body
    
    Write-Host "`nResponse:" -ForegroundColor Green
    $response | ConvertTo-Json -Depth 10
    
    if ($response.error) {
        Write-Host "`nError received:" -ForegroundColor Red
        Write-Host "Code: $($response.error.code)"
        Write-Host "Message: $($response.error.message)"
    } else {
        Write-Host "`nSuccess!" -ForegroundColor Green
    }
} catch {
    Write-Host "`nRequest failed:" -ForegroundColor Red
    Write-Host $_.Exception.Message
}
