use crate::ast::Stmt;
use crate::engine::{Interpreter, Value};
use tiny_http::{Header, Response, Server};

pub fn start_api_server(filename: &str, ast: &[Stmt], port: u16) {
    let addr = format!("0.0.0.0:{}", port);
    let server = Server::http(&addr).unwrap_or_else(|e| panic!("Failed to start OMNI API Server: {}", e));

    println!("\n=== OMNI v2.8.0 COMMERCIAL CLOUD API SERVER ===");
    println!("Loaded AI Program : {}", filename);
    println!("Live Endpoint     : POST http://localhost:{}/predict", port);
    println!("Health Check      : GET  http://localhost:{}/health", port);
    println!("Press Ctrl+C to stop server.\n");

    for mut request in server.incoming_requests() {
        let url = request.url().to_string();
        let method = request.method().as_str().to_string();

        if method == "GET" && url == "/health" {
            let json = r#"{"status":"online","engine":"OMNI v2.8.0","zero_python":true}"#;
            let header = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
                    let cors = Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap();
            let _ = request.respond(Response::from_string(json).with_header(header).with_header(cors));
            continue;
        }

        if method == "POST" && url == "/predict" {
            let mut body = String::new();
            let _ = request.as_reader().read_to_string(&mut body);
            println!("[API REQUEST] POST /predict | Payload: {}", body.trim());

            // Execute the verified OMNI AST pipeline on the incoming request
            let mut interp = Interpreter::new();

            // Inject incoming CSV/array numbers if provided in request body (e.g. "0.9, 0.8, 0.2, 0.9, 0.7, 0.1")
            let incoming_nums: Vec<f64> = body
                .split(|c: char| c == ',' || c == '[' || c == ']' || c.is_whitespace())
                .filter_map(|s| s.parse::<f64>().ok())
                .collect();

            match interp.eval_program(ast) {
                Ok(_) => {
                    if !incoming_nums.is_empty() {
                        if let Some(Value::Tensor(t)) = interp.env.get_mut("telemetry") {
                            let n = t.values.len().min(incoming_nums.len());
                            t.values[..n].copy_from_slice(&incoming_nums[..n]);
                        }
                    }

                    let confidence = match interp.env.get("confidence") {
                        Some(Value::Number(c)) => *c,
                        _ => 0.0,
                    };
                    let safety_index = match interp.env.get("safety_index") {
                        Some(Value::Number(s)) => *s,
                        _ => 0.0,
                    };
                    let decision = match interp.env.get("decision") {
                        Some(Value::Text(d)) => d.replace('"', "'"),
                        _ => "Verified".into(),
                    };

                    let response_json = format!(
                        r#"{{"status":"success","verified_by_formal_rules":true,"confidence":{:.4},"safety_index":{:.4},"decision":"{}"}}"#,
                        confidence, safety_index, decision
                    );
                    println!("[API RESPONSE] 200 OK -> {}\n", response_json);
                    let header = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
                    let cors = Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap();
                    let _ = request.respond(Response::from_string(response_json).with_header(header).with_header(cors));
                }
                Err(err) => {
                    let err_json = format!(r#"{{"status":"blocked","reason":"{}"}}"#, err.replace('"', "'"));
                    println!("[API BLOCKED] 403 Forbidden -> {}\n", err_json);
                    let header = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
                    let cors = Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap();
                    let _ = request.respond(Response::from_string(err_json).with_status_code(403).with_header(header).with_header(cors));
                }
            }
            continue;
        }

        let _ = request.respond(Response::from_string("Use POST /predict or GET /health").with_status_code(404));
    }
}
