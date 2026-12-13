"use client";
import React, { useState } from "react";

export default function OmniStudioDashboard() {
  const [sensors, setSensors] = useState("0.92, 0.88, 0.15, 0.95, 0.81, 0.10");
  const [result, setResult] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  async function runVerifiedPipeline() {
    setLoading(true);
    try {
      const payload = sensors.split(",").map((v) => parseFloat(v.trim()));
      const res = await fetch("http://localhost:8080/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      setResult(await res.json());
    } catch (err) {
      setResult({ status: "offline", reason: "Start backend with: omni serve science_aerospace.ai" });
    }
    setLoading(false);
  }

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 p-8 font-sans">
      <div className="max-w-3xl mx-auto bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
        <h1 className="text-2xl font-bold text-sky-400">OMNI v2.5.0 Enterprise & Aerospace Studio</h1>
        <p className="text-slate-400 text-sm mt-1">
          Powered by Pure-Rust Neuro-Symbolic AST Engine & Formal Grammar Verification
        </p>

        <div className="mt-6 flex gap-3">
          <input
            className="flex-1 bg-slate-950 border border-slate-700 rounded-lg px-4 py-2 text-sky-300"
            value={sensors}
            onChange={(e) => setSensors(e.target.value)}
            placeholder="Enter sensor / chemical / telemetry vector..."
          />
          <button
            onClick={runVerifiedPipeline}
            disabled={loading}
            className="bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold px-6 py-2 rounded-lg"
          >
            {loading ? "Verifying..." : "Execute Verified AI"}
          </button>
        </div>

        {result && (
          <pre className="mt-6 bg-slate-950 border border-slate-800 rounded-xl p-4 text-emerald-400 text-sm overflow-x-auto">
            {JSON.stringify(result, null, 2)}
          </pre>
        )}
      </div>
    </main>
  );
}
