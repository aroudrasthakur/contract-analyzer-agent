import { FormEvent, useEffect, useRef, useState } from "react";
import { Link, NavLink, Route, Routes, useNavigate } from "react-router-dom";
import { createAnalysis, getSettings, listAnalyses } from "./api";
import AnalysisPage from "./AnalysisPage";
import Dashboard from "./Dashboard";
import { displayStatus, formatBytes, formatNumber, formatWhen, humanizeToken, statusLabel } from "./format";
import RunActions from "./RunActions";
import StatusLabel from "./StatusLabel";
import type { HistoryRow, SettingsPayload } from "./types";

export default function App() {
  return (
    <div className="app">
      <aside className="nav">
        <Link to="/" className="brand" aria-label="Contract Analysis home">
          <img className="brand-mark" src="/logo.png?v=cream" alt="" />
          <span className="brand-name"><span>Contract</span><span>Analysis</span></span>
        </Link>
        <nav aria-label="Workspace">
          <NavLink to="/" end>
            <HomeIcon />
            Home
          </NavLink>
          <NavLink to="/new">
            <NewAnalysisIcon />
            New analysis
          </NavLink>
          <NavLink to="/history">
            <HistoryIcon />
            Analysis history
          </NavLink>
          <NavLink to="/settings">
            <SettingsIcon />
            Settings
          </NavLink>
        </nav>
      </aside>
      <main className="workspace">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/new" element={<NewAnalysis />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="/analyses/:analysisId" element={<AnalysisPage />} />
        </Routes>
      </main>
    </div>
  );
}

function HomeIcon() {
  return (
    <svg className="nav-icon" width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path d="M2.5 7.2 8 2.5l5.5 4.7V13a1 1 0 0 1-1 1H9.2V9.6H6.8V14H3.5a1 1 0 0 1-1-1V7.2Z" stroke="currentColor" strokeWidth="1.3" strokeLinejoin="round"/>
    </svg>
  );
}

function NewAnalysisIcon() {
  return (
    <svg className="nav-icon" width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path d="M8 3.2v9.6M3.2 8h9.6" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round"/>
    </svg>
  );
}

function HistoryIcon() {
  return (
    <svg className="nav-icon" width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path d="M3.2 4.2h9.6M3.2 8h9.6M3.2 11.8h6.4" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round"/>
    </svg>
  );
}

function SettingsIcon() {
  return (
    <svg className="nav-icon" width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path
        d="M6.55 1.7h2.9l.28 1.42c.4.12.78.3 1.12.54l1.28-.72 2.05 2.05-.72 1.28c.24.34.42.72.54 1.12l1.42.28v2.9l-1.42.28a4.7 4.7 0 0 1-.54 1.12l.72 1.28-2.05 2.05-1.28-.72a4.7 4.7 0 0 1-1.12.54l-.28 1.42h-2.9l-.28-1.42a4.7 4.7 0 0 1-1.12-.54l-1.28.72-2.05-2.05.72-1.28a4.7 4.7 0 0 1-.54-1.12L1.7 9.45v-2.9l1.42-.28c.12-.4.3-.78.54-1.12l-.72-1.28 2.05-2.05 1.28.72c.34-.24.72-.42 1.12-.54L6.55 1.7Z"
        stroke="currentColor"
        strokeWidth="1.2"
        strokeLinejoin="round"
      />
      <circle cx="8" cy="8" r="2.15" stroke="currentColor" strokeWidth="1.2" />
    </svg>
  );
}

function UploadIcon() {
  return (
    <svg width="26" height="30" viewBox="0 0 26 30" fill="none" aria-hidden="true">
      <path d="M5 1.5h10l7 7v18a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-23a2 2 0 0 1 2-2Z" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round"/>
      <path d="M15 1.5v7h7M12.5 23V13m-4 4 4-4 4 4" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round"/>
    </svg>
  );
}

function useHistory() {
  const [rows, setRows] = useState<HistoryRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    let live = true;
    setError(null);
    listAnalyses()
      .then((payload) => { if (live) setRows(payload.analyses); })
      .catch((err: Error) => { if (live) setError(err.message); });
    return () => { live = false; };
  }, [revision]);
  return { rows, error, retry: () => setRevision((value) => value + 1) };
}

function NewAnalysis() {
  const navigate = useNavigate();
  const [contract, setContract] = useState<File | null>(null);
  const [policy, setPolicy] = useState<File | null>(null);
  const [over, setOver] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const contractInput = useRef<HTMLInputElement>(null);
  const policyInput = useRef<HTMLInputElement>(null);

  const choose = (file: File | undefined) => {
    if (!file || busy) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError("Choose a PDF contract.");
      return;
    }
    setError(null);
    setContract(file);
  };

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!contract || busy) return;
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
    <div className="page landing-page">
      <header className="page-heading">
        <h1>New analysis</h1>
        <p className="muted">Review a contract against the general rulebook and, optionally, your company policy.</p>
      </header>
      <form onSubmit={(event) => void submit(event)} className="upload-form">
        <div className="form-heading">
          <h2>Contract document</h2>
          <span className="meta">PDF</span>
        </div>
        <div
          className={`dropzone ${over ? "over" : ""} ${contract ? "has-file" : ""}`}
          onDragOver={(event) => {
            event.preventDefault();
            if (!busy) setOver(true);
          }}
          onDragLeave={(event) => {
            if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setOver(false);
          }}
          onDrop={(event) => {
            event.preventDefault();
            setOver(false);
            choose(event.dataTransfer.files[0]);
          }}
        >
          <div className="upload-emblem"><UploadIcon /></div>
          <div className="upload-copy">
            <strong>{contract ? contract.name : "Drop your contract here"}</strong>
            <span className="muted">{contract ? formatBytes(contract.size) : "or browse for a PDF on your device"}</span>
          </div>
          <div className="row upload-actions">
            <button type="button" className="btn" disabled={busy} onClick={() => contractInput.current?.click()}>
              {contract ? "Replace file" : "Choose PDF"}
            </button>
            {contract ? (
              <button type="button" className="linkish" disabled={busy} onClick={() => { setContract(null); setError(null); }}>
                Remove
              </button>
            ) : null}
          </div>
          <input
            ref={contractInput}
            aria-label="Contract PDF"
            type="file"
            accept="application/pdf,.pdf"
            hidden
            disabled={busy}
            onChange={(event) => { choose(event.target.files?.[0]); event.target.value = ""; }}
          />
        </div>
        <div className="policy-row">
          <div className="policy-copy">
            <span className="field-title">Company policy <span className="meta">(optional)</span></span>
            <span className="muted">{policy ? policy.name : "Add a YAML policy to check contract terms against your requirements."}</span>
          </div>
          <div className="row upload-actions">
            <button type="button" className="btn" disabled={busy} onClick={() => policyInput.current?.click()}>
              {policy ? "Replace policy" : "Add policy"}
            </button>
            {policy ? <button type="button" className="linkish" disabled={busy} onClick={() => setPolicy(null)}>Remove</button> : null}
          </div>
          <input
            ref={policyInput}
            aria-label="Company policy"
            type="file"
            accept=".yaml,.yml,text/yaml"
            hidden
            disabled={busy}
            onChange={(event) => {
              const file = event.target.files?.[0];
              if (file) setPolicy(file);
              event.target.value = "";
            }}
          />
        </div>
        {error ? <p className="error notice" role="alert">{error}</p> : null}
        <div className="form-footer">
          <button className="btn primary start-button" type="submit" disabled={!contract || busy}>
            {busy ? <><span className="spinner" aria-hidden="true" /> Starting analysis…</> : <>Analyze contract <span aria-hidden="true">→</span></>}
          </button>
        </div>
      </form>
    </div>
  );
}

function HistoryPage() {
  const history = useHistory();
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState("all");
  const rows = history.rows;
  const statuses = Array.from(new Set((rows || []).map((row) => displayStatus(row.run_status, row.overall_analysis_status) || "Unknown")));
  const filtered = rows?.filter((row) =>
    (row.filename || row.analysis_id).toLowerCase().includes(query.trim().toLowerCase()) &&
    (status === "all" || (displayStatus(row.run_status, row.overall_analysis_status) || "Unknown") === status)
  ) ?? null;
  return (
    <div className="page">
      <header className="page-heading heading-with-action">
        <div><h1>Analysis history</h1><p className="muted">Open a previous contract or continue a review.</p></div>
        <Link className="btn primary" to="/new">New analysis</Link>
      </header>
      {!!rows?.length && (
        <div className="history-filters">
          <label className="search-field"><span className="sr-only">Search contracts</span><input type="search" placeholder="Search contracts" value={query} onChange={(event) => setQuery(event.target.value)} /></label>
          <label className="row"><span className="meta">Status</span><select value={status} onChange={(event) => setStatus(event.target.value)}><option value="all">All statuses</option>{statuses.map((item) => <option key={item} value={item}>{statusLabel(item)}</option>)}</select></label>
          <span className="meta results-count">{filtered?.length} of {rows.length} analyses</span>
        </div>
      )}
      <HistoryContent rows={filtered} error={history.error} retry={history.retry} filtered={!!rows?.length} onChanged={history.retry} />
    </div>
  );
}

function HistoryContent({ rows, error, retry, filtered = false, onChanged }: { rows: HistoryRow[] | null; error: string | null; retry: () => void; filtered?: boolean; onChanged: () => void }) {
  if (error) return <div className="empty-state" role="alert"><p className="error">{error}</p><button className="btn" type="button" onClick={retry}>Try again</button></div>;
  if (!rows) return <div className="empty-state row" role="status"><span className="spinner" aria-hidden="true" /> Loading analyses…</div>;
  if (!rows.length) return <div className="empty-state muted">{filtered ? "No analyses match these filters." : "No analyses yet. Upload a contract to begin."}</div>;
  return <HistoryTable rows={rows} onChanged={onChanged} />;
}

function HistoryTable({ rows, onChanged }: { rows: HistoryRow[]; onChanged: () => void }) {
  return (
    <div className="table-scroll">
      <table className="history analysis-history">
        <thead>
          <tr><th scope="col">Contract</th><th scope="col">Created</th><th scope="col">Status</th><th scope="col">Concerns</th><th scope="col">Updated</th><th scope="col">Actions</th><th scope="col"><span className="sr-only">Open analysis</span></th></tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const path = `/analyses/${row.analysis_id}`;
            const name = row.filename || row.analysis_id;
            return (
              <tr key={row.analysis_id}>
                <td className="contract-cell" data-label="Contract"><Link to={path} title={name}>{name}</Link></td>
                <td data-label="Created" className="tabular date-cell">{formatWhen(row.created_at)}</td>
                <td data-label="Status"><StatusLabel status={displayStatus(row.run_status, row.overall_analysis_status)} /></td>
                <td data-label="Concerns" className="tabular count-cell">{row.material_concerns}</td>
                <td data-label="Updated" className="tabular date-cell">{formatWhen(row.updated_at)}</td>
                <td data-label="Actions" className="actions-cell">
                  <RunActions analysisId={row.analysis_id} status={row.run_status} compact onCancelled={onChanged} onDeleted={onChanged} />
                </td>
                <td className="open-cell"><Link to={path} aria-label={`Open ${name}`} className="row-link" tabIndex={-1}>›</Link></td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function SettingsPage() {
  const [settings, setSettings] = useState<SettingsPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [revision, setRevision] = useState(0);
  const [loading, setLoading] = useState(true);

  const refresh = () => {
    setLoading(true);
    setError(null);
    setSettings(null);
    setRevision((value) => value + 1);
  };

  useEffect(() => {
    let live = true;
    getSettings()
      .then((payload) => { if (live) setSettings(payload); })
      .catch((err: Error) => { if (live) setError(err.message); })
      .finally(() => { if (live) setLoading(false); });
    return () => { live = false; };
  }, [revision]);

  const traceStatus = settings?.tracing.status?.toLowerCase();
  const traceEnabled = traceStatus === "enabled";
  const traceDisabled = traceStatus === "disabled" || traceStatus === "disabled_by_config";
  const traceTone = traceEnabled ? "success" : traceDisabled ? "neutral" : "attention";

  return (
    <div className="page settings-page">
      <header className="page-heading heading-with-action">
        <div>
          <h1>Settings</h1>
          <p className="muted">Read-only configuration from the backend.</p>
        </div>
        <button type="button" className="btn" onClick={refresh} disabled={loading}>
          {loading && <span className="spinner" aria-hidden="true" />}
          {loading ? "Loading settings…" : "Refresh settings"}
        </button>
      </header>

      {error ? (
        <section className="settings-state" role="alert">
          <h2>Settings unavailable</h2>
          <p className="error">{error}</p>
          <button type="button" className="btn" onClick={refresh}>Try again</button>
        </section>
      ) : settings ? (
        <div className="settings-grid">
          <section className="settings-panel" aria-labelledby="execution-settings">
            <header className="settings-panel-heading">
              <div>
                <h2 id="execution-settings">Execution</h2>
                <p className="muted">Model and orchestration limits.</p>
              </div>
            </header>
            <dl className="settings-list">
              <div className="settings-model-row">
                <dt>Model</dt>
                <dd>{settings.model || "Not reported"}</dd>
              </div>
              {settings.reasoning_effort && (
                <div><dt>Reasoning effort</dt><dd>{humanizeToken(settings.reasoning_effort)}</dd></div>
              )}
              <div><dt>LangGraph recursion limit</dt><dd className="tabular">{formatNumber(settings.recursion_limit)}</dd></div>
              <div><dt>Model request timeout</dt><dd className="tabular">{formatNumber(settings.llm_request_timeout_seconds)} seconds</dd></div>
            </dl>
          </section>

          <section className="settings-panel" aria-labelledby="observability-settings">
            <header className="settings-panel-heading">
              <div>
                <h2 id="observability-settings">Observability</h2>
                <p className="muted">LangSmith tracing and content capture.</p>
              </div>
              <span className={`status-indicator tone-${traceTone}`}>
                <span className="status-dot" aria-hidden="true" />
                {traceEnabled ? "Configured" : traceDisabled ? "Disabled" : "Needs attention"}
              </span>
            </header>
            <dl className="settings-list">
              <div><dt>Tracing status</dt><dd className={`tone-${traceTone}`}>{humanizeToken(settings.tracing.status).replace(/\bapi\b/gi, "API").replace(/\bsdk\b/gi, "SDK").replace(/langsmith/gi, "LangSmith")}</dd></div>
              <div><dt>Tracing requested</dt><dd>{settings.tracing.tracing_requested ? "Yes" : "No"}</dd></div>
              <div><dt>LangSmith project</dt><dd>{settings.tracing.project || "Not reported"}</dd></div>
              <div>
                <dt>Trace content</dt>
                <dd className={settings.tracing.trace_content ? "tone-attention" : ""}>
                  {settings.tracing.trace_content ? "Full content" : "Metadata only"}
                </dd>
              </div>
            </dl>
            <div className={`settings-privacy ${settings.tracing.trace_content ? "settings-privacy-attention" : ""}`}>
              <strong>{settings.tracing.trace_content ? "Contract content capture configured" : "Metadata-only capture configured"}</strong>
              <p>
                {settings.tracing.trace_content
                  ? "When tracing is enabled, contract text, prompts and model responses may be exported to LangSmith."
                  : "When tracing is enabled, trace content is excluded. This does not change what is sent to the configured model provider."}
              </p>
            </div>
          </section>
          <p className="settings-footnote meta">Change these values in the backend configuration, then refresh to see the reported settings. Tracing status reflects configuration, not a live connectivity test.</p>
        </div>
      ) : (
        <div className="settings-state row" role="status">
          <span className="spinner" aria-hidden="true" /> Loading backend configuration…
        </div>
      )}
    </div>
  );
}
