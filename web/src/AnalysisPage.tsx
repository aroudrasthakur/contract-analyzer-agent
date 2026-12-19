import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  documentUrl,
  getAnalysis,
  getMetrics,
  getReport,
  getTextReport,
  subscribeEvents,
} from "./api";
import CoverageView from "./CoverageView";
import FindingsPanel from "./FindingsPanel";
import { phaseLabel, statusLabel } from "./format";
import HumanReview from "./HumanReview";
import MetricsDrawer from "./MetricsDrawer";
import PdfViewer from "./PdfViewer";
import ReportView from "./ReportView";
import type { ActivityEvent, AnalysisState, MetricsPayload, ReportView as ReportViewData } from "./types";

type View = "findings" | "coverage" | "review" | "report";
type MobilePane = "document" | "findings" | "review";

export default function AnalysisPage() {
  const { analysisId = "" } = useParams();
  const [state, setState] = useState<AnalysisState | null>(null);
  const [activity, setActivity] = useState<ActivityEvent[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [offline, setOffline] = useState(false);
  const [view, setView] = useState<View>("findings");
  const [page, setPage] = useState(1);
  const [pageCount, setPageCount] = useState(0);
  const [zoom, setZoom] = useState(1.1);
  const [fitWidth, setFitWidth] = useState(true);
  const [pdfError, setPdfError] = useState<string | null>(null);
  const [split, setSplit] = useState(58);
  const [mobile, setMobile] = useState<MobilePane>("findings");
  const [report, setReport] = useState<ReportViewData | null>(null);
  const [reportJson, setReportJson] = useState<unknown>(null);
  const [reportText, setReportText] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);
  const [metricsOpen, setMetricsOpen] = useState(false);
  const drag = useRef(false);
  const [wide, setWide] = useState(() => window.innerWidth > 980);

  useEffect(() => {
    const onResize = () => setWide(window.innerWidth > 980);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const refresh = useCallback(async () => {
    const next = await getAnalysis(analysisId);
    setState(next);
    setOffline(false);
    if (next.final_report) {
      try {
        const payload = await getReport(analysisId);
        setReport(payload.view);
        setReportJson(payload.json);
        const readable = await getTextReport(analysisId);
        setReportText(readable.text);
      } catch {
        /* report may still be assembling */
      }
    }
    if (next.run_status === "AWAITING_HUMAN") {
      setView("review");
      setMobile("review");
    }
  }, [analysisId]);

  useEffect(() => {
    let cancelled = false;
    refresh().catch((err: Error) => {
      if (!cancelled) setError(err.message);
    });
    const stop = subscribeEvents(
      analysisId,
      (events, snapshot) => {
        setActivity((current) => mergeActivity(current, events));
        setState((current) => ({
          ...(current || snapshot),
          ...snapshot,
          findings: snapshot.findings?.length ? snapshot.findings : current?.findings || [],
          document_available: snapshot.document_available ?? current?.document_available,
          upload: snapshot.upload ?? current?.upload,
        }));
        setOffline(false);
      },
      () => {
        void refresh();
      },
      () => setOffline(true),
    );
    const poll = window.setInterval(() => {
      refresh().catch(() => setOffline(true));
    }, 4000);
    return () => {
      cancelled = true;
      stop();
      window.clearInterval(poll);
    };
  }, [analysisId, refresh]);

  useEffect(() => {
    const move = (event: PointerEvent) => {
      if (!drag.current) return;
      const ratio = (event.clientX / window.innerWidth) * 100;
      setSplit(Math.min(72, Math.max(38, ratio)));
    };
    const up = () => {
      drag.current = false;
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    return () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
  }, []);

  const concerns = useMemo(
    () =>
      (state?.findings || []).filter((finding) =>
        ["RISK_IDENTIFIED", "AMBIGUOUS", "MISSING", "UNVERIFIED"].includes(finding.status),
      ).length,
    [state],
  );
  const unresolved = (state?.pending_review_items || []).length;
  const running = state?.run_status === "IN_PROGRESS" || !state?.run_status;
  const filename = state?.upload?.filename || state?.document?.filename || "Contract";
  const warnings = state?.document?.pages.filter((item) => item.extraction_status !== "COMPLETE") || [];

  const openPage = (next: number) => {
    setPage(next);
    setMobile("document");
  };

  const download = (filenameValue: string, content: string, type: string) => {
    const blob = new Blob([content], { type });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filenameValue;
    link.click();
    URL.revokeObjectURL(url);
  };

  if (error) {
    return (
      <div className="page">
        <h1>Analysis</h1>
        <p className="error">{error}</p>
        <Link to="/history">Return to history</Link>
      </div>
    );
  }

  if (!state) {
    return (
      <div className="page">
        <h1>Analysis</h1>
        <p className="muted">Loading analysis…</p>
      </div>
    );
  }

  return (
    <div
      className="review-shell"
      style={
        wide
          ? { gridTemplateColumns: `minmax(0, ${split}%) 6px minmax(280px, ${100 - split}%)` }
          : undefined
      }
    >
      <div className="mobile-switch" style={{ gridColumn: "1 / -1" }}>
        <button type="button" className={mobile === "document" ? "active" : ""} onClick={() => setMobile("document")}>
          Document
        </button>
        <button type="button" className={mobile === "findings" ? "active" : ""} onClick={() => setMobile("findings")}>
          Findings
        </button>
        <button type="button" className={mobile === "review" ? "active" : ""} onClick={() => { setMobile("review"); setView("review"); }}>
          Human review
        </button>
      </div>
      <section className={`doc-pane ${mobile !== "document" ? "hidden-mobile" : ""}`}>
        <div className="pane-bar">
          <button type="button" className="btn" onClick={() => setPage((value) => Math.max(1, value - 1))} disabled={page <= 1}>
            Previous
          </button>
          <span className="tabular">
            Page {page} of {pageCount || state.document?.page_count || "—"}
          </span>
          <button
            type="button"
            className="btn"
            onClick={() => setPage((value) => Math.min(pageCount || value + 1, value + 1))}
            disabled={pageCount > 0 && page >= pageCount}
          >
            Next
          </button>
          <button type="button" className="btn" onClick={() => { setFitWidth(false); setZoom((value) => Math.max(0.6, value - 0.1)); }}>
            Zoom out
          </button>
          <button type="button" className="btn" onClick={() => { setFitWidth(false); setZoom((value) => Math.min(2.4, value + 0.1)); }}>
            Zoom in
          </button>
          <button type="button" className="btn" onClick={() => setFitWidth(true)}>
            Fit width
          </button>
          {state.document_available ? (
            <a className="btn" href={documentUrl(analysisId, true)}>
              Download
            </a>
          ) : null}
        </div>
        {warnings.length ? (
          <p className="warning" style={{ padding: "8px 12px", margin: 0 }}>
            Extraction warnings: {warnings.map((item) => `page ${item.page_number} ${item.extraction_status.toLowerCase()}`).join("; ")}
          </p>
        ) : null}
        {pdfError ? <p className="error" style={{ padding: "8px 12px" }}>{pdfError}</p> : null}
        <div className="pane-scroll">
          {state.document_available ? (
            <PdfViewer
              analysisId={analysisId}
              page={page}
              zoom={zoom}
              fitWidth={fitWidth}
              onPageCount={setPageCount}
              onError={setPdfError}
            />
          ) : (
            <p className="muted" style={{ padding: 16 }}>
              The original PDF is not available for this analysis.
            </p>
          )}
          {state.document?.pages.find((item) => item.page_number === page)?.text ? (
            <details style={{ padding: "0 16px 16px" }}>
              <summary>Extracted text for this page</summary>
              <p style={{ whiteSpace: "pre-wrap" }}>
                {state.document.pages.find((item) => item.page_number === page)?.text}
              </p>
            </details>
          ) : null}
        </div>
      </section>
      <div
        className="splitter"
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize review panels"
        tabIndex={0}
        onPointerDown={() => {
          drag.current = true;
        }}
      />
      <section className={`findings-pane ${mobile === "document" ? "hidden-mobile" : ""}`}>
        <div className="review-header">
          <h1 className="contract-title">{filename}</h1>
          <p className="meta">
            {statusLabel(state.final_report ? String((state.final_report as { overall_analysis_status?: string }).overall_analysis_status || state.run_status) : state.run_status)}
            {" · "}
            <span className="tabular">{concerns}</span> concerns
            {" · "}
            <span className="tabular">{unresolved}</span> unresolved
          </p>
          <div className="row">
            {report ? (
              <button type="button" className="btn" onClick={() => setView("report")}>
                Report
              </button>
            ) : null}
            <button
              type="button"
              className="btn"
              onClick={() => {
                getMetrics(analysisId)
                  .then(setMetrics)
                  .catch(() => setMetrics(null));
                setMetricsOpen(true);
              }}
            >
              Metrics
            </button>
            <Link to="/">New analysis</Link>
          </div>
        </div>
        {offline ? <p className="warning" style={{ padding: "8px 16px" }}>Connection interrupted. Retrying from persisted state.</p> : null}
        {state.errors?.length ? <p className="error" style={{ padding: "8px 16px" }}>{state.errors.join(" ")}</p> : null}
        {running ? (
          <div style={{ padding: "12px 16px" }}>
            <div className="row">
              <span className="spinner" aria-hidden="true" />
              <strong>{phaseLabel(state.phase)}</strong>
            </div>
            <ol className="activity">
              {activity.map((item, index) => (
                <li key={`${item.timestamp}-${index}`}>{item.message}</li>
              ))}
            </ol>
          </div>
        ) : null}
        <div className="tabs">
          {(["findings", "coverage", "review", "report"] as View[]).map((item) => (
            <button key={item} type="button" className={view === item ? "active" : ""} onClick={() => setView(item)}>
              {item === "review" ? "Human review" : item === "coverage" ? "Rule coverage" : item[0].toUpperCase() + item.slice(1)}
            </button>
          ))}
        </div>
        <div className="pane-scroll">
          {view === "findings" ? <FindingsPanel findings={state.findings || []} onOpenPage={openPage} /> : null}
          {view === "coverage" ? (
            <CoverageView
              state={state}
              onOpenFinding={() => setView("findings")}
            />
          ) : null}
          {view === "review" ? (
            <HumanReview
              analysisId={analysisId}
              items={state.pending_review_items || []}
              decisions={state.human_decisions || []}
              onOpenPage={openPage}
              onSubmitted={() => {
                void refresh();
              }}
            />
          ) : null}
          {view === "report" ? (
            report ? (
              <ReportView
                view={report}
                text={reportText}
                onOpenPage={openPage}
                onDownloadJson={() => download(`${analysisId}.json`, JSON.stringify(reportJson, null, 2), "application/json")}
                onDownloadText={() => download(`${analysisId}.txt`, reportText || "", "text/plain")}
              />
            ) : (
              <p className="muted" style={{ padding: 16 }}>
                The report is not available yet.
              </p>
            )
          ) : null}
        </div>
      </section>
      {metricsOpen ? <MetricsDrawer metrics={metrics} onClose={() => setMetricsOpen(false)} /> : null}
    </div>
  );
}

function mergeActivity(current: ActivityEvent[], incoming: ActivityEvent[]): ActivityEvent[] {
  const seen = new Set(current.map((item) => `${item.timestamp}-${item.message}`));
  const next = [...current];
  for (const item of incoming) {
    const key = `${item.timestamp}-${item.message}`;
    if (!seen.has(key)) {
      seen.add(key);
      next.push(item);
    }
  }
  return next;
}
