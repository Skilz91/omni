<?php
// PHP / Laravel Client for OMNI v2.7.0
$payload = json_encode([0.92, 0.88, 0.15, 0.95, 0.81, 0.10]);

$ch = curl_init("http://localhost:8080/predict");
curl_setopt($ch, CURLOPT_RETURNTRANSFER, true);
curl_setopt($ch, CURLOPT_POST, true);
curl_setopt($ch, CURLOPT_POSTFIELDS, $payload);
curl_setopt($ch, CURLOPT_HTTPHEADER, ["Content-Type: application/json"]);

$response = curl_exec($ch);
curl_close($ch);

echo "OMNI Verified Response: " . $response . PHP_EOL;
?>
