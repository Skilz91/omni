// Java 11+ / Spring Boot Client for OMNI v2.7.0
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;

public class OmniJavaClient {
    public static void main(String[] args) throws Exception {
        HttpClient client = HttpClient.newHttpClient();
        String jsonPayload = "[0.92, 0.88, 0.15, 0.95, 0.81, 0.10]";

        HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create("http://localhost:8080/predict"))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(jsonPayload))
                .build();

        HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString());
        System.out.println("OMNI Verified Response: " + response.body());
    }
}
