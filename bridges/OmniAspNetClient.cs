// C# / ASP.NET Core & Visual Studio Client for OMNI v2.7.0
// Start OMNI backend with: omni serve industrial_agent.ai
using System;
using System.Net.Http;
using System.Net.Http.Json;
using System.Threading.Tasks;

public class OmniClient
{
    private static readonly HttpClient _http = new HttpClient();

    public static async Task<string> PredictAsync(double[] telemetry)
    {
        var response = await _http.PostAsJsonAsync("http://localhost:8080/predict", telemetry);
        response.EnsureSuccessStatusCode();
        return await response.Content.ReadAsStringAsync();
    }

    public static async Task Main()
    {
        double[] sample = { 0.92, 0.88, 0.15, 0.95, 0.81, 0.10 };
        string verifiedJson = await PredictAsync(sample);
        Console.WriteLine("OMNI Verified Response: " + verifiedJson);
    }
}
