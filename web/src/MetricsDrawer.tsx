import { formatNumber } from "./format";
import type { MetricsPayload } from "./types";

export default function MetricsDrawer({
  metrics,
  onClose,
}: {
  metrics: MetricsPayload | null;
  onClose: () => void;
}) {
  const data = metrics?.metrics || {};
  const execution = (data.execution_metrics || {}) as Record<string, unknown>;
  const rows: Array<[string, unknown]> = [
    ["Model", metrics?.model],
    ["LLM calls", data.llm_requests ?? execution.llm_calls],
    ["Agent iterations", data.review_agent_iterations ?? execution.review_iterations],
    ["Graph steps", data.langgraph_node_executions],
    ["Tool calls", data.tool_calls ?? execution.tool_calls],
    ["Calculator executions", data.calculator_calls],
    ["Input tokens", data.input_tokens ?? execution.input_tokens],
    ["Output tokens", data.output_tokens ?? execution.output_tokens],
    ["Total tokens", data.total_tokens],
    ["Cached tokens", data.cached_input_tokens],
    ["Reasoning tokens", data.reasoning_tokens],
    ["Recursion limit", data.recursion_limit ?? execution.recursion_limit],
    ["Active processing time", data.active_execution_seconds ?? execution.active_seconds],
    ["Total elapsed time", data.wall_clock_seconds],
    ["Human waiting time", data.human_waiting_seconds],
    ["Estimated API cost", data.estimated_cost_usd ?? execution.estimated_cost_usd],
    ["Trace identifier", metrics?.trace_id],
  ];

  return (
    <aside className="drawer" role="dialog" aria-label="Execution metrics">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h2 className="panel-title">Execution metrics</h2>
        <button type="button" className="btn" onClick={onClose}>
          Close
        </button>
      </div>
      {!metrics ? (
        <p className="muted">Metrics are unavailable.</p>
      ) : (
        <>
          <p className="meta">
            Tracing: {metrics.tracing_status.replaceAll("_", " ")}
            {metrics.trace_content ? " · content tracing enabled" : " · metadata only"}
          </p>
          <table className="history">
            <tbody>
              {rows.map(([label, value]) => (
                <tr key={label}>
                  <th>{label}</th>
                  <td className="tabular">{display(value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {metrics.trace_url ? (
            <p>
              <a href={metrics.trace_url} target="_blank" rel="noreferrer">
                Open in LangSmith
              </a>
            </p>
          ) : (
            <p className="muted">A LangSmith trace URL is not available.</p>
          )}
        </>
      )}
    </aside>
  );
}

function display(value: unknown): string {
  if (value === null || value === undefined || value === "") return "Unavailable";
  if (typeof value === "number") return formatNumber(value);
  return String(value);
}
