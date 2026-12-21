import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  documentUrl,
  getAnalysis,
  getMetrics,
  getReport,
  getTextReport,
  subscribeEvents,
  resumeAnalysis,
  type ResumeDecision,
} from "./api";
import CoverageView from "./CoverageView";
import FindingsPanel from "./FindingsPanel";
import { displayStatus, phaseLabel } from "./format";
import StatusLabel from "./StatusLabel";
import HumanReview from "./HumanReview";
import MetricsDrawer from "./MetricsDrawer";
import PdfViewer from "./PdfViewer";
import ReportView from "./ReportView";
import RunActions from "./RunActions";
import type { ActivityEvent, AnalysisState, Evidence, MetricsPayload, ReportView as ReportViewData } from "./types";
import type { HighlightQuote } from "./pdfHighlight";

type View = "findings" | "coverage" | "review" | "report";
type MobilePane = "document" | "findings";

export default function AnalysisPage() {
  const { analysisId = "" } = useParams();
  const navigate = useNavigate();
  const [state, setState] = useState<AnalysisState | null>(null);
  const [activity, setActivity] = useState<ActivityEvent[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [offline, setOffline] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [streamRevision, setStreamRevision] = useState(0);
  const resumeLock = useRef(false);
  const refreshSequence = useRef(0);
  const [view, setView] = useState<View>("findings");
  const [page, setPage] = useState(1);
  const [pageCount, setPageCount] = useState(0);
  const [zoom, setZoom] = useState(1.1);
  const [fitWidth, setFitWidth] = useState(true);
  const [pdfError, setPdfError] = useState<string | null>(null);
  const [split, setSplit] = useState(50);
  const [mobile, setMobile] = useState<MobilePane>("findings");
  const [report, setReport] = useState<ReportViewData | null>(null);
  const [reportText, setReportText] = useState<string | null>(null);
  const reportReady = useRef(false);
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);
  const [metricsOpen, setMetricsOpen] = useState(false);
  const drag = useRef(false);
  const shell = useRef<HTMLDivElement>(null);
  const analysisScroll = useRef<HTMLDivElement>(null);
  const [requestedFinding, setRequestedFinding] = useState<string | null>(null);
  const [highlights, setHighlights] = useState<HighlightQuote[]>([]);

  const refresh = useCallback(async () => {
    const sequence = ++refreshSequence.current;
    const next = await getAnalysis(analysisId);
    if (refreshSequence.current !== sequence) return;
    setState(next);
    setOffline(false);
    setError(null);
    if (next.final_report && ["COMPLETE", "INCOMPLETE", "FAILED"].includes(next.run_status || "")) {
      if (reportReady.current) return;
      try {
        const payload = await getReport(analysisId);
        if (refreshSequence.current !== sequence) return;
        setReport(payload.view);
        const readable = await getTextReport(analysisId);
        if (refreshSequence.current === sequence) {
          setReportText(readable.text);
          reportReady.current = true;
        }
      } catch {
        /* report may still be assembling */
      }
    }
  }, [analysisId]);

  useEffect(() => {
    let cancelled = false;
    reportReady.current = false;
    setReport(null);
    setReportText(null);
    setHighlights([]);
    setPage(1);
    refresh().catch((err: Error) => {
      if (!cancelled) setError(err.message);
    });
    const stop = subscribeEvents(
      analysisId,
      (events) => {
        // Poll the authoritative status endpoint for checkpoint and job state.
        // A queued event snapshot from before resume must not re-enable forms.
        setActivity((current) => mergeActivity(current, events));
      },
      () => {
        void refresh().catch(() => setOffline(true));
      },
      () => setOffline(true),
    );
    const poll = window.setInterval(() => {
      refresh().catch(() => setOffline(true));
    }, 2000);
    return () => {
      cancelled = true;
      ++refreshSequence.current;
      stop();
      window.clearInterval(poll);
    };
  }, [analysisId, refresh, streamRevision]);

  useEffect(() => {
    const move = (event: PointerEvent) => {
      if (!drag.current) return;
      const bounds = shell.current?.getBoundingClientRect();
      if (!bounds) return;
      const ratio = ((event.clientX - bounds.left) / bounds.width) * 100;
      setSplit(Math.min(65, Math.max(35, ratio)));
    };
    const up = () => {
      drag.current = false;
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
    return () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
    };
  }, []);

  const reviewReady = state?.run_status === "AWAITING_HUMAN" && state.interrupted === true;
  const canSubmit = reviewReady && !submitting && !offline;

  useEffect(() => {
    if (reviewReady) {
      setView("review");
      setMobile("findings");
    }
  }, [reviewReady]);

  const submitHumanDecisions = async (decisions: ResumeDecision[]) => {
    if (!canSubmit || resumeLock.current) throw new Error("An analysis or decision is already in progress.");
    resumeLock.current = true;
    setSubmitting(true);
    try {
      await resumeAnalysis(analysisId, decisions);
      // Invalidate any status request started before the successful POST.
      ++refreshSequence.current;
      setState((current) => current ? { ...current, run_status: "IN_PROGRESS", interrupted: false } : current);
      setReport(null);
      setReportText(null);
      reportReady.current = false;
      // The original SSE stream closes at the human interrupt.
      setStreamRevision((value) => value + 1);
    } catch (err) {
      void refresh().catch(() => setOffline(true));
      throw err;
    } finally {
      resumeLock.current = false;
      setSubmitting(false);
    }
  };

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
  const status = displayStatus(state?.run_status, (state?.final_report as { overall_analysis_status?: string } | null)?.overall_analysis_status);
  const warnings = state?.document?.pages.filter((item) => item.extraction_status !== "COMPLETE") || [];

  useEffect(() => {
    if (!requestedFinding) analysisScroll.current?.scrollTo({ top: 0 });
  }, [view, requestedFinding]);

  const openPage = (next: number) => {
    setPage(next);
    setMobile("document");
  };

  const highlightEvidence = (quotes: Evidence[]) => {
    const next = quotes
      .filter((quote) => quote.exact_quote.trim())
      .map((quote) => ({ page_number: quote.page_number, exact_quote: quote.exact_quote }));
    setHighlights(next);
    const first = next[0];
    if (first) {
      setPage(first.page_number);
      setMobile("document");
    }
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
        <Link to="/">Return to dashboard</Link>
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
      ref={shell}
      style={{ "--document-share": `${split}fr`, "--analysis-share": `${100 - split}fr` } as CSSProperties}
    >
      <header className="review-header">
        <div className="review-heading">
          <Link to="/" className="review-back">‹ Dashboard</Link>
          <h1 className="contract-title">{filename}</h1>
          <div className="review-summary">
            <StatusLabel status={status} />
            <span><strong className="tabular">{concerns}</strong> {concerns === 1 ? "concern" : "concerns"}</span>
            <span><strong className="tabular">{unresolved}</strong> awaiting review</span>
          </div>
        </div>
        <div className="review-header-actions">
          <RunActions
            analysisId={analysisId}
            status={state.run_status}
            onCancelled={() => {
              reportReady.current = false;
              void refresh().catch(() => setOffline(true));
            }}
            onDeleted={() => navigate("/history")}
          />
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
          <Link className="btn primary" to="/new">New analysis</Link>
        </div>
      </header>
      <div className="mobile-switch" aria-label="Workspace panel">
        <button type="button" aria-pressed={mobile === "document"} className={mobile === "document" ? "active" : ""} onClick={() => setMobile("document")}>
          Document
        </button>
        <button type="button" aria-pressed={mobile !== "document"} className={mobile !== "document" ? "active" : ""} onClick={() => setMobile("findings")}>
          Analysis
        </button>
      </div>
      <section className={`doc-pane ${mobile !== "document" ? "hidden-mobile" : ""}`}>
        <div className="pane-bar">
          <div className="document-pagination">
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
          </div>
          <div className="document-tools">
            <button type="button" className="btn zoom-button" aria-label="Zoom out" onClick={() => { setFitWidth(false); setZoom((value) => Math.max(0.6, value - 0.1)); }}>
              −
            </button>
            <button type="button" className="btn zoom-button" aria-label="Zoom in" onClick={() => { setFitWidth(false); setZoom((value) => Math.min(2.4, value + 0.1)); }}>
              +
            </button>
            <button type="button" className="btn" aria-pressed={fitWidth} onClick={() => setFitWidth(true)}>
              Fit width
            </button>
            {state.document_available ? (
              <a className="btn" href={documentUrl(analysisId, true)}>
                Download
              </a>
            ) : null}
          </div>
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
              highlights={highlights}
              onPageCount={setPageCount}
              onError={setPdfError}
            />
          ) : (
            <p className="muted" style={{ padding: 16 }}>
              The original PDF is not available for this analysis.
            </p>
          )}
          {state.document?.pages.find((item) => item.page_number === page)?.text ? (
            <details className="extracted-page">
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
        aria-valuemin={35}
        aria-valuemax={65}
        aria-valuenow={Math.round(split)}
        tabIndex={0}
        onKeyDown={(event) => {
          if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
            event.preventDefault();
            setSplit((value) => Math.min(65, Math.max(35, value + (event.key === "ArrowLeft" ? -2 : 2))));
          }
        }}
        onPointerDown={() => {
          drag.current = true;
        }}
      />
      <section className={`findings-pane ${mobile === "document" ? "hidden-mobile" : ""}`}>
        <div className="tabs">
          {(["findings", "coverage", "review", "report"] as View[]).map((item) => (
            <button key={item} type="button" className={view === item ? "active" : ""} aria-pressed={view === item} onClick={() => { setView(item); setRequestedFinding(null); }}>
              {item === "review" ? "Human review" : item === "coverage" ? "Rule coverage" : item[0].toUpperCase() + item.slice(1)}
            </button>
          ))}
        </div>
        <div className="pane-scroll analysis-scroll" ref={analysisScroll}>
          <div className="workspace-notices">
            {offline ? <p className="warning" style={{ padding: "8px 16px" }}>Connection interrupted. Retrying from persisted state.</p> : null}
            {state.errors?.length ? <p className="error" style={{ padding: "8px 16px" }}>{state.errors.join(" ")}</p> : null}
            {running ? (
              <div className="activity-panel" role="status">
                <div className="row">
                  <span className="spinner" aria-hidden="true" />
                  <strong>{phaseLabel(state.phase)}</strong>
                </div>
                <ol className="activity" aria-label="Recent activity">
                  {activity.slice(-8).map((item, index) => (
                    <li key={`${item.timestamp}-${index}`}>{item.message}</li>
                  ))}
                </ol>
              </div>
            ) : null}
          </div>
          <div className="analysis-view" key={view}>
            {view === "findings" ? <FindingsPanel key={requestedFinding || "all"} findings={state.findings || []} initialOpenId={requestedFinding} running={running} onOpenPage={openPage} /> : null}
            {view === "coverage" ? (
              <CoverageView
                state={state}
                onOpenFinding={(id) => { setRequestedFinding(id); setView("findings"); }}
                onHighlightEvidence={highlightEvidence}
              />
            ) : null}
            {view === "review" ? (
              <HumanReview
                items={state.pending_review_items || []}
                decisions={state.human_decisions || []}
                allItems={state.human_review_items || []}
                onOpenPage={openPage}
                canSubmit={canSubmit}
                submitting={submitting}
                onSubmitDecisions={submitHumanDecisions}
              />
            ) : null}
            {view === "report" ? (
              report ? (
                <ReportView
                  view={report}
                  text={reportText}
                  onOpenPage={openPage}
                  onDownloadText={() => { if (reportText) download(`${analysisId}.txt`, reportText, "text/plain"); }}
                />
              ) : (
                <p className="muted" style={{ padding: 16 }}>
                  The report is not available yet.
                </p>
              )
            ) : null}
          </div>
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
