import { useMemo, useState } from "react";

export default function App() {
  const [featuresText, setFeaturesText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
const loadSample = () => {
  setFeaturesText("0,4,0.8782,0,0,0,4,3,0, ..."); // paste your full 36 values here
};

  // --- UI helpers ---
  const labelFromPred = (pred) => (pred === 1 ? "🚨 Threat Detected" : "✅ Normal / Safe");

  const badgeStyle = (pred) => ({
    padding: "6px 10px",
    borderRadius: "8px",
    display: "inline-block",
    fontWeight: 600,
    background: pred === 1 ? "#ffe6e6" : "#e9f7ef",
    color: pred === 1 ? "#b00020" : "#0f5132",
    border: pred === 1 ? "1px solid #ffb3b3" : "1px solid #b7e4c7",
  });

  // --- Parse & validate input ---
  const parseFeatures = () => {
    const arr = featuresText
      .replace(/\n/g, " ")
      .split(/[\s,]+/)
      .filter(Boolean)
      .map((x) => Number(x));

    if (arr.some((v) => Number.isNaN(v))) throw new Error("Only numeric values allowed");
    if (arr.length !== 36) throw new Error(`Must be exactly 36 values (you entered ${arr.length})`);
    return arr;
  };

  // live validation message
  const validation = useMemo(() => {
    try {
      const arr = parseFeatures();
      return { ok: true, msg: `✅ Valid input (${arr.length} values)` };
    } catch (e) {
      return { ok: false, msg: `❌ ${e.message}` };
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [featuresText]);

  // --- API caller ---
  const callAPI = async (endpoint) => {
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const features = parseFeatures();
      
      const getValidation = () => {
  try {
    const arr = parseFeatures();
    return { ok: true, count: arr.length };
  } catch (e) {
    return { ok: false, message: e.message };
  }
};

const validation = getValidation();

      const res = await fetch(`http://127.0.0.1:8000${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ features }),
      });

      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Prediction failed");

      setResult({ endpoint, data, time: new Date().toLocaleString() });
    } catch (err) {
      setError(err.message);
    }

    setLoading(false);
  };

  return (
    <div style={{ padding: 24, maxWidth: 950, margin: "auto", fontFamily: "Arial" }}>
      <h1 style={{ fontSize: 54, marginBottom: 10 }}>AI Network Threat Detection</h1>
      <p style={{ fontSize: 16 }}>
        Paste <b>36 feature values</b> (comma or space separated) and predict using XGBoost or LSTM.
      </p>

      <textarea
        rows={7}
        style={{ width: "100%", fontSize: 14, padding: 12 }}
        placeholder="Paste 36 feature values here..."
        value={featuresText}
        onChange={(e) => setFeaturesText(e.target.value)}
      
        {validation.ok ? (
  <p style={{ color: "green" }}>✅ Valid input ({validation.count} values)</p>
) : (
  <p style={{ color: "red" }}>❌ {validation.message}</p>
)}
 
/>

      <p style={{ marginTop: 10, color: validation.ok ? "green" : "red", fontWeight: 600 }}>
        {validation.msg}
      </p>

      <div style={{ display: "flex", gap: 14, marginTop: 12 }}>
       <button disabled={!validation.ok || loading} onClick={() => callAPI("/predict/xgb")}>
  Predict with XGBoost
</button>

       <button disabled={!validation.ok || loading} onClick={() => callAPI("/predict/lstm")} style={{ marginLeft: 10 }}>
  Predict with LSTM
</button>

<button disabled={!validation.ok || loading} onClick={() => callAPI("/predict/both")} style={{ marginLeft: 10 }}>
  Compare Both Models
</button>
<button onClick={loadSample} style={{ marginLeft: 10 }}>
  Load Sample
</button>

      </div>

      {loading && <p style={{ marginTop: 14 }}>⏳ Loading...</p>}
      {error && <p style={{ marginTop: 14, color: "red" }}>{error}</p>}

      {/* Result Output */}
      {result && (
        <div
          style={{
            marginTop: 22,
            padding: 20,
            borderRadius: 14,
            border: "1px solid #ddd",
            background: "#f6fff8",
          }}
        >
          <h2 style={{ fontSize: 40, marginTop: 0 }}>Result Output</h2>
          <p style={{ fontSize: 16 }}>
            <b>Time:</b> {result.time}
          </p>

          {/* XGB */}
          {result.endpoint === "/predict/xgb" && (
            <>
              <p style={{ fontSize: 18 }}>
                <b>Model:</b> XGBoost
              </p>
              <p style={{ fontSize: 18 }}>
                <b>Prediction:</b> {result.data.prediction}{" "}
                <span style={badgeStyle(result.data.prediction)}>
                  {labelFromPred(result.data.prediction)}
                </span>
              </p>
            </>
          )}

          {/* LSTM */}
          {result.endpoint === "/predict/lstm" && (
            <>
              <p style={{ fontSize: 18 }}>
                <b>Model:</b> LSTM
              </p>
              <p style={{ fontSize: 18 }}>
                <b>Prediction:</b> {result.data.prediction}{" "}
                <span style={badgeStyle(result.data.prediction)}>
                  {labelFromPred(result.data.prediction)}
                </span>
              </p>
              <p style={{ fontSize: 18 }}>
                <b>Confidence:</b> {(result.data.probability * 100).toFixed(2)}%
              </p>
            </>
          )}

          {/* BOTH */}
          {result.endpoint === "/predict/both" && (
            <>
              <p style={{ fontSize: 18 }}>
                <b>Model Comparison</b>
              </p>

              <p style={{ fontSize: 18 }}>
                <b>XGBoost:</b> {result.data.xgb.prediction}{" "}
                <span style={badgeStyle(result.data.xgb.prediction)}>
                  {labelFromPred(result.data.xgb.prediction)}
                </span>
              </p>

              <p style={{ fontSize: 18 }}>
                <b>LSTM:</b> {result.data.lstm.prediction}{" "}
                <span style={badgeStyle(result.data.lstm.prediction)}>
                  {labelFromPred(result.data.lstm.prediction)}
                </span>
                <br />
                <b>Confidence:</b> {(result.data.lstm.probability * 100).toFixed(2)}%
              </p>
            </>
          )}
        </div>
      )}
    </div>
  );
}
<div style={{ marginTop: 30, color: "#444" }}>
  <h3>About this Project</h3>
  <p>
    This system detects malicious network traffic using Machine Learning (XGBoost)
    and Deep Learning (LSTM). Users paste 36 network flow features and get threat predictions.
  </p>
</div>

