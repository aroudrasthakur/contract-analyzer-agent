import { useState } from "react";
import { citationValidity, displayStatus, humanizeReportText, humanizeToken, severityClass, statusLabel } from "./format";
import type { Finding, HumanDecision, ReportView as ReportViewData } from "./types";

export default function ReportView({
  view,
  text,
  onDownloadText,
  onOpenPage,
}: {
  view: ReportViewData;
  text: string | null;
  onDownloadText: () => void;
  onOpenPage: (page: number) => void;
}) {
  const report = view.report;
  const [readableOpen, setReadableOpen] = useState(false);
  const substantiatedRisk = view.risk_detail?.overall_level || "NONE";
  const unresolvedRisk = view.risk_detail?.highest_unresolved_severity || "NONE";
  const overviewSeverity = highestOf(substantiatedRisk, unresolvedRisk);
  const status = displayStatus(view.run_status, report.overall_analysis_status);

  return (
    <div className="report-view">
      <div className="report-toolbar">
        <button
          type="button"
          className="btn"
          aria-expanded={readableOpen}
          onClick={() => setReadableOpen((value) => !value)}
        >
          {readableOpen ? "Hide readable report" : "Read report"}
        </button>
        <button type="button" className="btn" onClick={onDownloadText} disabled={!text}>
          Download readable report
        </button>
      </div>

      {readableOpen ? (
        <section className="report-box report-readable">
          <h2>Readable report</h2>
          {text ? <pre>{text}</pre> : <p className="muted">The readable report is not available yet.</p>}
        </section>
      ) : null}

      <section className={`report-box report-overview ${severityClass(overviewSeverity)}`}>
        <h2>Overview</h2>
        <dl className="report-facts">
          <div><dt>Contract</dt><dd>{report.filename}</dd></div>
          <div><dt>Status</dt><dd>{statusLabel(status)}</dd></div>
          <div><dt>Execution status</dt><dd>{statusLabel(view.run_status)}</dd></div>
          <div><dt>Analytical resolution</dt><dd>{statusLabel(report.overall_analysis_status)}</dd></div>
          <div><dt>Highest substantiated commercial risk</dt><dd className={`sev-${substantiatedRisk}`}>{humanizeToken(substantiatedRisk)}</dd></div>
          <div><dt>Highest unresolved material issue</dt><dd className={`sev-${unresolvedRisk}`}>{humanizeToken(unresolvedRisk)}</dd></div>
          <div><dt>Contract type</dt><dd>{humanizeToken(report.classification.primary_type)}</dd></div>
          <div><dt>Classification confidence</dt><dd>{humanizeToken(report.classification.confidence)}</dd></div>
          <div><dt>Parties</dt><dd>{view.parties?.length ? view.parties.join(", ") : "Not identified"}</dd></div>
        </dl>
        {report.classification.explanation ? <p>{report.classification.explanation}</p> : null}
      </section>

      <section className="report-box">
        <h2>Purpose and scope</h2>
        <p>{view.purpose_and_scope || "Not recorded."}</p>
      </section>

      <section className="report-box">
        <h2>Executive summary</h2>
        <p className="report-summary">{humanizeReportText(report.executive_summary)}</p>
      </section>

      {view.calculations?.length ? (
        <section className="report-box">
          <h2>Calculations</h2>
          <ul className="report-list">
            {view.calculations.map((item) => <li key={item}>{humanizeCalculation(item)}</li>)}
          </ul>
        </section>
      ) : null}

      <FindingGroup title="Financial findings" findings={report.financial_findings} onOpenPage={onOpenPage} />
      <FindingGroup title="Lifecycle findings" findings={report.lifecycle_findings} onOpenPage={onOpenPage} />
      <FindingGroup title="Obligations" findings={report.obligations_findings} onOpenPage={onOpenPage} />
      <FindingGroup title="Legal and commercial risks" findings={report.legal_risk_findings} onOpenPage={onOpenPage} />
      <FindingGroup title="Completeness findings" findings={report.completeness_findings} onOpenPage={onOpenPage} />

      {view.company_policy_evaluations?.length ? (
        <section className="report-box">
          <h2>Company-policy outcomes</h2>
          <ul className="report-list">
            {view.company_policy_evaluations.map((item) => <li key={item}>{item}</li>)}
          </ul>
        </section>
      ) : null}

      <section className="report-box">
        <h2>Unresolved issues</h2>
        {report.unresolved_findings.length || view.unresolved_material_issues?.length ? (
          <>
            {report.unresolved_findings.map((finding) => (
              <FindingCard key={finding.finding_id} finding={finding} onOpenPage={onOpenPage} />
            ))}
            {view.unresolved_material_issues?.length ? (
              <ul className="report-list">
                {view.unresolved_material_issues.map((item) => <li key={item}>{humanizeReportText(item)}</li>)}
              </ul>
            ) : null}
          </>
        ) : (
          <p className="muted">None recorded.</p>
        )}
      </section>

      <section className="report-box">
        <h2>Human interpretations and decisions</h2>
        <p className="muted">Recorded human interpretations are separate from original contractual evidence.</p>
        {report.human_decisions.length ? (
          report.human_decisions.map((decision) => <DecisionCard key={decision.review_id} decision={decision} />)
        ) : (
          <p className="muted">None recorded.</p>
        )}
      </section>

      {report.rule_coverage?.length ? (
        <section className="report-box">
          <h2>Rule coverage</h2>
          <p className="muted">Rule coverage records whether rules were evaluated. It does not measure semantic verification or contractual correctness.</p>
          <ul className="report-list">
            {report.rule_coverage.map((entry) => (
              <li key={entry.rule_id}>
                {entry.rule_id}: {entry.evaluated ? "evaluated" : "not evaluated"}
                {entry.finding_ids.length ? ` · findings ${entry.finding_ids.join(", ")}` : ""}
              </li>
            ))}
          </ul>
        </section>
      ) : null}

      {view.extraction_quality?.length || report.extraction_warnings.length ? (
        <section className="report-box">
          <h2>Extraction quality</h2>
          <ul className="report-list">
            {(view.extraction_quality || []).map((item) => <li key={item}>{humanizeExtraction(item)}</li>)}
            {report.extraction_warnings.map((item) => <li key={item}>{item}</li>)}
          </ul>
        </section>
      ) : null}
    </div>
  );
}

function FindingGroup({
  title,
  findings,
  onOpenPage,
}: {
  title: string;
  findings: Finding[];
  onOpenPage: (page: number) => void;
}) {
  return (
    <section className="report-box">
      <h2>{title}</h2>
      {findings.length ? (
        findings.map((finding) => <FindingCard key={finding.finding_id} finding={finding} onOpenPage={onOpenPage} />)
      ) : (
        <p className="muted">None recorded.</p>
      )}
    </section>
  );
}

function FindingCard({
  finding,
  onOpenPage,
}: {
  finding: Finding;
  onOpenPage: (page: number) => void;
}) {
  return (
    <article className={`report-finding ${severityClass(finding.severity)}`}>
      <header>
        <h3>{finding.title}</h3>
        <p className="report-finding-meta">
          <span className={`status-${finding.status}`}>{humanizeToken(finding.status)}</span>
          <span className={`sev-${finding.severity}`}>{humanizeToken(finding.severity)} severity</span>
          <span>{finding.verification_status ? humanizeToken(finding.verification_status) : "Not reviewed"}</span>
          <span>Citation {humanizeToken(citationValidity(finding))}</span>
          <span>Interpretation {humanizeToken(finding.interpretation_status || "NOT_REQUIRED")}</span>
          <span>Human {humanizeToken(finding.human_resolution || "NOT_REQUIRED")}</span>
        </p>
      </header>
      <p>{finding.observation}</p>
      {finding.reasoning ? <p className="muted">{finding.reasoning}</p> : null}
      {finding.affected_parties?.length ? (
        <p><strong>Affected parties.</strong> {finding.affected_parties.join(", ")}</p>
      ) : null}
      {finding.consequences ? (
        <p><strong>Practical consequences.</strong> {finding.consequences}</p>
      ) : null}
      {finding.evidence.length ? (
        <div className="report-evidence">
          <h4>Evidence</h4>
          {finding.evidence.map((quote, index) => (
            <blockquote className="quote review-evidence-quote" key={`${quote.page_number}-${index}`}>
              <button type="button" onClick={() => onOpenPage(quote.page_number)}>
                Page {quote.page_number}
                {quote.section_id ? ` · Section ${quote.section_id}` : ""}
              </button>
              <div>{quote.exact_quote}</div>
            </blockquote>
          ))}
        </div>
      ) : null}
    </article>
  );
}

function DecisionCard({ decision }: { decision: HumanDecision }) {
  return (
    <article className="report-decision">
      <p><strong>{humanizeToken(decision.decision_type)}</strong></p>
      {decision.selected_interpretation ? <p>{humanizeReportText(decision.selected_interpretation)}</p> : null}
      <p className="muted">{humanizeReportText(decision.justification)}</p>
      <p className="meta">{decision.reviewer}</p>
    </article>
  );
}

function highestOf(left: string, right: string): string {
  const order = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "NONE"];
  return order.find((level) => level === left || level === right) || "NONE";
}

function humanizeCalculation(value: string): string {
  return value.replace(" -> ", " = ").replaceAll("_", " ");
}

function humanizeExtraction(value: string): string {
  return value.replace("COMPLETE", "complete").replace("PARTIAL", "partial").replace("UNREADABLE", "unreadable");
}
