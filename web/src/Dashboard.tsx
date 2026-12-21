import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { getMetrics, listAnalyses } from "./api";
import { displayStatus, formatNumber, formatWhen } from "./format";
import RunActions from "./RunActions";
import StatusLabel from "./StatusLabel";
import type { HistoryRow, MetricsPayload } from "./types";

const RECENT_LIMIT = 6;

type MetricsState = {
  analysisId: string;
  data?: MetricsPayload;
  error?: string;
};

export default function Dashboard() {
  const [rows, setRows] = useState<HistoryRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [metricsState, setMetricsState] = useState<MetricsState | null>(null);
  const [historyRevision, setHistoryRevision] = useState(0);
  const [metricsRevision, setMetricsRevision] = useState(0);

  useEffect(() => {
    let live = true;
    setError(null);
    setRows(null);
    listAnalyses()
      .then((payload) => {
        if (!live) return;
        setRows(payload.analyses);
        setSelectedId((current) => current || payload.analyses[0]?.analysis_id || null);
      })
      .catch((err: Error) => { if (live) setError(err.message); });
    return () => { live = false; };
  }, [historyRevision]);

  const recent = useMemo(() => (rows || []).slice(0, RECENT_LIMIT), [rows]);
  const selected = recent.find((row) => row.analysis_id === selectedId) || recent[0] || null;
  const analysisId = selected?.analysis_id;

  useEffect(() => {
    if (!analysisId) return;
    let live = true;
    setMetricsState({ analysisId });
    getMetrics(analysisId)
      .then((data) => { if (live) setMetricsState({ analysisId, data }); })
      .catch((err: Error) => { if (live) setMetricsState({ analysisId, error: err.message }); });
    return () => { live = false; };
  }, [analysisId, metricsRevision]);

  // Never show the previous contract's metrics while a new selection is loading.
  const currentMetrics = metricsState?.analysisId === analysisId ? metricsState : null;
  const awaiting = rows?.filter((row) => displayStatus(row.run_status, row.overall_analysis_status) === "AWAITING_HUMAN").length;
  const concerns = rows?.reduce((sum, row) => sum + row.material_concerns, 0);

  return (
    <div className="page dashboard-page">
      <header className="page-heading heading-with-action">
        <div>
          <h1>Dashboard</h1>
          <p className="muted">Contract reviews and execution metrics.</p>
        </div>
        <Link className="btn primary" to="/new"><span className="button-plus" aria-hidden="true">+</span> New analysis</Link>
      </header>

      {error ? (
        <div className="dashboard-state" role="alert">
          <p className="error">{error}</p>
          <button className="btn" onClick={() => setHistoryRevision((value) => value + 1)}>Try again</button>
        </div>
      ) : !rows ? (
        <div className="dashboard-state row" role="status"><span className="spinner" aria-hidden="true" /> Loading dashboard…</div>
      ) : (
        <>
          <dl className="dashboard-overview" aria-label="Analysis overview">
            <OverviewStat label="Total analyses" value={rows.length} />
            <OverviewStat label="Awaiting human review" value={awaiting ?? 0} tone={awaiting ? "attention" : undefined} />
            <OverviewStat label="Material concerns" value={concerns ?? 0} />
          </dl>
          {!recent.length ? (
            <section className="dashboard-state">
              <h2>No analyses yet</h2>
              <p className="muted">Upload a contract to start your first review.</p>
              <Link to="/new" className="btn primary">Upload contract</Link>
            </section>
          ) : (
            <div className="dashboard-grid">
              <section className="dashboard-list dashboard-panel" aria-labelledby="recent-title">
                <header className="dashboard-panel-heading">
                  <div><h2 id="recent-title">Recent analyses</h2><p className="meta">Showing {recent.length} of {rows.length}</p></div>
                  <Link to="/history" className="text-action">View all <span aria-hidden="true">›</span></Link>
                </header>
                <ul className="analysis-select-list">
                  {recent.map((row) => {
                    const name = row.filename || row.analysis_id;
                    const active = row.analysis_id === analysisId;
                    return (
                      <li key={row.analysis_id}>
                        <button
                          type="button"
                          className="analysis-select"
                          aria-pressed={active}
                          aria-controls="selected-analysis"
                          onClick={() => setSelectedId(row.analysis_id)}
                        >
                          <span className="analysis-select-name" title={name}>{name}</span>
                          <span className="analysis-select-meta">
                            <StatusLabel status={displayStatus(row.run_status, row.overall_analysis_status)} />
                            <span className="analysis-select-count tabular">{row.material_concerns} {row.material_concerns === 1 ? "concern" : "concerns"}</span>
                          </span>
                          <span className="analysis-select-date">{formatWhen(row.updated_at || row.created_at)}</span>
                          <span className="analysis-select-arrow" aria-hidden="true">›</span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </section>

              {selected && (
                <section id="selected-analysis" className="dashboard-panel dashboard-detail" aria-label="Selected analysis">
                  <div key={selected.analysis_id} className="dashboard-detail-content">
                    <header className="dashboard-detail-heading">
                      <div className="dashboard-contract">
                        <h2>{selected.filename || selected.analysis_id}</h2>
                        <div className="dashboard-summary">
                          <StatusLabel status={displayStatus(selected.run_status, selected.overall_analysis_status)} />
                          <span className="meta">Updated {formatWhen(selected.updated_at)}</span>
                        </div>
                      </div>
                      <div className="dashboard-detail-actions">
                        <RunActions
                          analysisId={selected.analysis_id}
                          status={selected.run_status}
                          onCancelled={() => setHistoryRevision((value) => value + 1)}
                          onDeleted={() => {
                            setSelectedId(null);
                            setHistoryRevision((value) => value + 1);
                          }}
                        />
                        <Link className="btn" to={`/analyses/${selected.analysis_id}`}>Open analysis <span aria-hidden="true">›</span></Link>
                      </div>
                    </header>
                    <div className="dashboard-metric-area" aria-busy={!currentMetrics?.data && !currentMetrics?.error}>
                      {currentMetrics?.error ? (
                        <div className="dashboard-metric-state" role="alert">
                          <p className="error">{currentMetrics.error}</p>
                          <button className="btn" onClick={() => setMetricsRevision((value) => value + 1)}>Retry metrics</button>
                        </div>
                      ) : currentMetrics?.data ? (
                        <MetricsChart metrics={currentMetrics.data} />
                      ) : (
                        <div className="dashboard-metric-state row" role="status"><span className="spinner" aria-hidden="true" /> Loading execution metrics…</div>
                      )}
                    </div>
                  </div>
                </section>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}

function OverviewStat({ label, value, tone }: { label: string; value: number; tone?: "attention" }) {
  return (
    <div className="overview-stat">
      <dt>{label}</dt>
      <dd className={`tabular ${tone ? "tone-attention" : ""}`}>{formatNumber(value)}</dd>
    </div>
  );
}

function metricNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null;
}

function MetricBar({ label, value, max }: { label: string; value: number | null; max: number }) {
  const width = value === null ? 0 : Math.min((value / max) * 100, 100);
  return (
    <div className="metric-bar">
      <div className="metric-bar-label">
        <span>{label}</span><strong className="tabular">{value === null ? "Unavailable" : formatNumber(value)}</strong>
      </div>
      <div className="metric-bar-track" aria-hidden="true">
        <div className="metric-bar-fill" style={{ width: `${width}%` }} />
      </div>
    </div>
  );
}

function MetricsChart({ metrics }: { metrics: MetricsPayload }) {
  const data = metrics.metrics || {};
  const execution = (data.execution_metrics || {}) as Record<string, unknown>;
  const activity = [
    { label: "LLM calls", value: metricNumber(data.llm_requests ?? execution.llm_calls) },
    { label: "Tool calls", value: metricNumber(data.tool_calls ?? execution.tool_calls) },
    { label: "Graph steps", value: metricNumber(data.langgraph_node_executions) },
  ];
  const input = metricNumber(data.input_tokens ?? execution.input_tokens);
  const output = metricNumber(data.output_tokens ?? execution.output_tokens);
  const total = metricNumber(data.total_tokens) ?? (input !== null && output !== null ? input + output : null);
  const seconds = metricNumber(data.active_execution_seconds ?? execution.active_seconds);
  const cost = metricNumber(data.estimated_cost_usd ?? execution.estimated_cost_usd);
  const maxActivity = Math.max(...activity.map((item) => item.value ?? 0), 1);
  const maxTokens = Math.max(input ?? 0, output ?? 0, 1);

  return (
    <div className="dashboard-metrics">
      <div className="dashboard-metric-heading">
        <h3>Execution metrics</h3>
        {metrics.model && <span className="dashboard-model meta" title={metrics.model}>{metrics.model}</span>}
      </div>
      <dl className="execution-summary">
        <div><dt>Active time</dt><dd className="tabular">{seconds === null ? "Unavailable" : `${formatNumber(seconds)} s`}</dd></div>
        <div><dt>Total tokens</dt><dd className="tabular">{total === null ? "Unavailable" : formatNumber(total)}</dd></div>
        <div><dt>Estimated cost</dt><dd className="tabular">{cost === null ? "Unavailable" : `$${cost.toFixed(4)}`}</dd></div>
      </dl>
      <div className="metric-charts">
        <section className="metric-chart" aria-label="Graph activity for the selected analysis">
          <h3>Graph activity</h3>
          {activity.map((item) => <MetricBar key={item.label} label={item.label} value={item.value} max={maxActivity} />)}
        </section>
        <section className="metric-chart token-chart" aria-label="Token usage for the selected analysis">
          <h3>Token usage</h3>
          <MetricBar label="Input tokens" value={input} max={maxTokens} />
          <MetricBar label="Output tokens" value={output} max={maxTokens} />
          <p className="metric-note">Cached input <strong className="tabular">{formatNumber(metricNumber(data.cached_input_tokens))}</strong></p>
        </section>
      </div>
      {metrics.trace_url && (
        <div className="dashboard-metric-footer">
          <a className="text-action" href={metrics.trace_url} target="_blank" rel="noreferrer">Open LangSmith trace <span aria-hidden="true">›</span></a>
        </div>
      )}
    </div>
  );
}
