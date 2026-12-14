# Python Native PyO3 Extension Integration (import omni)
import omni

clean = omni.sanitize_prompt("Summarize clinical claim #8821.")
gap, compliant = omni.audit_bias([0.86, 0.88, 0.85], [0.84, 0.87, 0.85], 0.05)
idx, conf, passed = omni.verified_infer([2.8, 0.4, -0.5], 0.80)
print(f"Compliant={compliant} | Confidence={conf:.2%} | Passed={passed}")
