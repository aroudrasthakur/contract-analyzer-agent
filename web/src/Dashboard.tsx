import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { getMetrics, listAnalyses } from "./api";
import { displayStatus, formatNumber, formatWhen } from "./format";
import StatusLabel from "./StatusLabel";
import type { HistoryRow, MetricsPayload } from "./types";

const RECENT_LIMIT = 6;

export default function Dashboard() {
  const [rows, setRows] = useState<HistoryRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);
  const [metricsError, setMetricsError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    listAnalyses()
      .then((payload) => {
        if (!live) return;
        setRows(payload.analyses);
        setSelectedId((current) => current || payload.analyses[0]?.analysis_id || null);
      })
      .catch((err: Error) => {
        if (live) setError(err.message);
      });
    return () => {
      live = false;
    };
  }, []);

  const recent = useMemo(() => (rows || []).slice(0, RECENT_LIMIT), [rows]);
  const selected = recent.find((row) => row.analysis_id === selectedId) || recent[0] || null;

  useEffect(() => {
    if (!selected) {
      setMetrics(null);
      return;
    }
    let live = true;
    setMetricsError(null);
    getMetrics(selected.analysis_id)
      .then((payload) => {
        if (live) setMetrics(payload);
      })
      .catch((err: Error) => {
        if (!live) return;
        setMetrics(null);
        setMetricsError(err.message);
      });
    return () => {
      live = false;
    };
  }, [selected?.analysis_id]);

  return (
    <div className="page dashboard-page">
      <header className="page-heading heading-with-action">
        <div>
          <h1>Dashboard</h1>
          <p className="muted">Recent contract reviews and execution metrics.</p>
        </div>
        <Link className="btn green" to="/new">New analysis</Link>
      </header>

      {error ? <p className="error notice" role="alert">{error}</p> : null}
      {!rows && !error ? <p className="muted" role="status">Loading dashboard…</p> : null}

      {rows && !recent.length ? (
        <section className="report-box">
          <h2>No analyses yet</h2>
          <p className="muted">Upload a contract to start the first review.</p>
        </section>
      ) : null}

      {recent.length ? (
        <>
          <div className="dashboard-tabs" role="tablist" aria-label="Recently analyzed documents">
            {recent.map((row) => {
              const name = row.filename || row.analysis_id;
              const active = row.analysis_id === selected?.analysis_id;
              return (
                <button
                  key={row.analysis_id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  className={active ? "active" : ""}
                  onClick={() => setSelectedId(row.analysis_id)}
                >
                  {name}
                </button>
              );
            })}
          </div>

          {selected ? (
            <section className="report-box dashboard-selected">
              <div className="dashboard-selected-heading">
                <div>
                  <h2>{selected.filename || selected.analysis_id}</h2>
                  <p className="meta">Updated {formatWhen(selected.updated_at)}</p>
                </div>
                <Link className="btn" to={`/analyses/${selected.analysis_id}`}>Open analysis</Link>
              </div>
              <div className="dashboard-summary">
                <StatusLabel status={displayStatus(selected.run_status, selected.overall_analysis_status)} />
                <span><strong className="tabular">{selected.material_concerns}</strong> concerns</span>
              </div>
            </section>
          ) : null}

          <section className="report-box">
            <h2>Graph metrics</h2>
            {metricsError ? <p className="error">{metricsError}</p> : null}
            {!metrics && !metricsError ? <p className="muted">Loading metrics…</p> : null}
            {metrics ? <MetricsChart metrics={metrics} recent={recent} /> : null}
          </section>
        </>
      ) : null}
    </div>
  );
}

function MetricsChart({ metrics, recent }: { metrics: MetricsPayload; recent: HistoryRow[] }) {
  const data = metrics.metrics || {};
  const activity = [
    { label: "LLM calls", value: numberValue(data.llm_requests) },
    { label: "Tool calls", value: numberValue(data.tool_calls) },
    { label: "Graph steps", value: numberValue(data.langgraph_node_executions) },
  ];
  const tokens = [
    { label: "Input tokens", value: numberValue(data.input_tokens) },
    { label: "Output tokens", value: numberValue(data.output_tokens) },
  ];
  const maxActivity = Math.max(...activity.map((item) => item.value), 1);
  const maxTokens = Math.max(...tokens.map((item) => item.value), 1);
  const maxConcerns = Math.max(...recent.map((row) => row.material_concerns), 1);
  const activeSeconds = numberValue(data.active_execution_seconds);

  return (
    <div className="dashboard-metrics">
      <div className="metric-chart" aria-label="Graph activity for the selected analysis">
        <h3>Graph activity</h3>
        {activity.map((item) => (
          <MetricBar key={item.label} label={item.label} value={item.value} max={maxActivity} display={formatNumber(item.value)} />
        ))}
        <p className="metric-note">Active seconds <strong className="tabular">{formatNumber(activeSeconds)} s</strong></p>
      </div>
      <div className="metric-chart" aria-label="Token usage for the selected analysis">
        <h3>Token usage</h3>
        {tokens.map((item) => (
          <MetricBar key={item.label} label={item.label} value={item.value} max={maxTokens} display={formatNumber(item.value)} />
        ))}
      </div>
      <div className="metric-chart" aria-label="Material concerns in recent analyses">
        <h3>Recent concerns</h3>
        {recent.map((row) => (
          <MetricBar
            key={row.analysis_id}
            label={row.filename || row.analysis_id}
            value={row.material_concerns}
            max={maxConcerns}
            display={String(row.material_concerns)}
          />
        ))}
      </div>
    </div>
  );
}

function MetricBar({
  label,
  value,
  max,
  display,
}: {
  label: string;
  value: number;
  max: number;
  display: string;
}) {
  const width = max > 0 ? Math.max(value > 0 ? 6 : 0, Math.round((value / max) * 100)) : 0;
  return (
    <div className="metric-bar">
      <div className="metric-bar-label">
        <span>{label}</span>
        <span className="tabular">{display}</span>
      </div>
      <div className="metric-bar-track" aria-hidden="true">
        <div className="metric-bar-fill" style={{ width: `${width}%` }} />
      </div>
    </div>
  );
}

function numberValue(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? value : 0;
}
