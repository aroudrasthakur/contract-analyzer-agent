import { FormEvent, useEffect, useState } from "react";
import { NavLink, Route, Routes, useNavigate } from "react-router-dom";
import { createAnalysis, getSettings, listAnalyses } from "./api";
import AnalysisPage from "./AnalysisPage";
import { formatBytes, formatWhen, statusLabel } from "./format";
import type { HistoryRow, SettingsPayload } from "./types";

export default function App() {
  return (
    <div className="app">
      <aside className="nav">
        <p className="brand">Contract Analysis</p>
        <nav>
          <NavLink to="/" end>
            New analysis
          </NavLink>
          <NavLink to="/history">Analysis history</NavLink>
          <NavLink to="/settings">Settings</NavLink>
        </nav>
      </aside>
      <div className="workspace">
        <Routes>
          <Route path="/" element={<NewAnalysis />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="/analyses/:analysisId" element={<AnalysisPage />} />
        </Routes>
      </div>
    </div>
  );
}

function NewAnalysis() {
  const navigate = useNavigate();
  const [contract, setContract] = useState<File | null>(null);
  const [policy, setPolicy] = useState<File | null>(null);
  const [over, setOver] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [recent, setRecent] = useState<HistoryRow[]>([]);

  useEffect(() => {
    listAnalyses()
      .then((payload) => setRecent(payload.analyses.slice(0, 5)))
      .catch(() => setRecent([]));
  }, []);

  const choose = (file: File | undefined) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Upload a PDF contract.");
      return;
    }
    setError(null);
    setContract(file);
  };

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!contract) {
      setError("Select a contract PDF before starting.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const created = await createAnalysis(contract, policy);
      navigate(`/analyses/${created.analysis_id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "The analysis could not be started.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="page">
      <h1>Contract Analysis</h1>
      <form onSubmit={(event) => void submit(event)}>
        <div
          className={`dropzone ${over ? "over" : ""}`}
          onDragOver={(event) => {
            event.preventDefault();
            setOver(true);
          }}
          onDragLeave={() => setOver(false)}
          onDrop={(event) => {
            event.preventDefault();
            setOver(false);
            choose(event.dataTransfer.files[0]);
          }}
        >
          <p>Contract PDF</p>
          <label className="btn">
            Choose file
            <input
              type="file"
              accept="application/pdf,.pdf"
              hidden
              onChange={(event) => choose(event.target.files?.[0])}
            />
          </label>
          {contract ? (
            <p>
              {contract.name} · <span className="tabular">{formatBytes(contract.size)}</span>{" "}
              <button type="button" className="linkish" onClick={() => setContract(null)}>
                Remove
              </button>
            </p>
          ) : (
            <p className="muted">Drop a PDF here, or choose a file.</p>
          )}
        </div>
        <label className="field">
          Company policy (optional)
          <input
            type="file"
            accept=".yaml,.yml,text/yaml"
            onChange={(event) => setPolicy(event.target.files?.[0] || null)}
          />
        </label>
        {policy ? (
          <p className="meta">
            {policy.name}{" "}
            <button type="button" className="linkish" onClick={() => setPolicy(null)}>
              Remove
            </button>
          </p>
        ) : null}
        {error ? <p className="error">{error}</p> : null}
        <button className="btn primary" type="submit" disabled={!contract || busy}>
          {busy ? "Starting analysis…" : "Analyze contract"}
        </button>
      </form>
      <section style={{ marginTop: 36 }}>
        <h2>Recent analyses</h2>
        {recent.length === 0 ? (
          <p className="muted">No analyses yet. Upload a contract to begin.</p>
        ) : (
          <HistoryTable rows={recent} />
        )}
      </section>
    </div>
  );
}

function HistoryPage() {
  const [rows, setRows] = useState<HistoryRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    listAnalyses()
      .then((payload) => setRows(payload.analyses))
      .catch((err: Error) => setError(err.message));
  }, []);
  return (
    <div className="page">
      <h1>Analysis history</h1>
      {error ? <p className="error">{error}</p> : null}
      {rows && rows.length === 0 ? <p className="muted">No analyses yet. Upload a contract to begin.</p> : null}
      {rows && rows.length > 0 ? <HistoryTable rows={rows} /> : null}
    </div>
  );
}

function HistoryTable({ rows }: { rows: HistoryRow[] }) {
  return (
    <table className="history">
      <thead>
        <tr>
          <th>Contract</th>
          <th>Date</th>
          <th>Status</th>
          <th>Concerns</th>
          <th>Updated</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row.analysis_id}>
            <td>
              <NavLink to={`/analyses/${row.analysis_id}`}>{row.filename || row.analysis_id}</NavLink>
            </td>
            <td className="tabular">{formatWhen(row.created_at)}</td>
            <td>{statusLabel(row.overall_analysis_status || row.run_status)}</td>
            <td className="tabular">{row.material_concerns}</td>
            <td className="tabular">{formatWhen(row.updated_at)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function SettingsPage() {
  const [settings, setSettings] = useState<SettingsPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    getSettings()
      .then(setSettings)
      .catch((err: Error) => setError(err.message));
  }, []);
  return (
    <div className="page">
      <h1>Settings</h1>
      {error ? <p className="error">{error}</p> : null}
      {settings ? (
        <table className="history">
          <tbody>
            <tr>
              <th>Model</th>
              <td>{settings.model}</td>
            </tr>
            <tr>
              <th>LangGraph recursion limit</th>
              <td className="tabular">{settings.recursion_limit}</td>
            </tr>
            <tr>
              <th>Model request timeout</th>
              <td className="tabular">{settings.llm_request_timeout_seconds} seconds</td>
            </tr>
            <tr>
              <th>LangSmith tracing</th>
              <td>{settings.tracing.status.replaceAll("_", " ")}</td>
            </tr>
            <tr>
              <th>Trace content</th>
              <td>{settings.tracing.trace_content ? "Enabled" : "Disabled"}</td>
            </tr>
            <tr>
              <th>LangSmith project</th>
              <td>{settings.tracing.project}</td>
            </tr>
          </tbody>
        </table>
      ) : (
        <p className="muted">Loading settings…</p>
      )}
    </div>
  );
}
