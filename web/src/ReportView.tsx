import type { ReactNode } from "react";
import type { Finding, ReportView as ReportViewData } from "./types";
import { statusLabel } from "./format";

export default function ReportView({
  view,
  text,
  onDownloadJson,
  onDownloadText,
  onOpenPage,
}: {
  view: ReportViewData;
  text: string | null;
  onDownloadJson: () => void;
  onDownloadText: () => void;
  onOpenPage: (page: number) => void;
}) {
  const report = view.report;
  return (
    <div style={{ padding: "16px" }}>
      <div className="row" style={{ marginBottom: 16 }}>
        <button type="button" className="btn" onClick={onDownloadJson}>
          Download JSON report
        </button>
        <button type="button" className="btn" onClick={onDownloadText} disabled={!text}>
          Download readable report
        </button>
      </div>
      <Section title="Contract identification">
        <p>{report.filename}</p>
        <p>
          {report.classification.primary_type.replaceAll("_", " ")} · {report.classification.confidence}
        </p>
        <p className="muted">{report.classification.explanation}</p>
      </Section>
      <Section title="Contracting parties">
        <p>{view.parties?.length ? view.parties.join(", ") : "Not identified in the report."}</p>
      </Section>
      <Section title="Purpose and scope">
        <p>{view.purpose_and_scope || "Not recorded."}</p>
      </Section>
      <Section title="Overall analysis status">
        <p>{statusLabel(report.overall_analysis_status)}</p>
      </Section>
      <Section title="Executive review summary">
        <p>{report.executive_summary}</p>
      </Section>
      <FindingSection title="Material supported risks" findings={supportedRisks(view)} onOpenPage={onOpenPage} />
      <FindingSection title="Financial inconsistencies" findings={report.financial_findings} onOpenPage={onOpenPage} />
      <FindingSection title="Lifecycle findings" findings={report.lifecycle_findings} onOpenPage={onOpenPage} />
      <FindingSection title="Obligations" findings={report.obligations_findings} onOpenPage={onOpenPage} />
      <FindingSection title="Legal and commercial risk findings" findings={report.legal_risk_findings} onOpenPage={onOpenPage} />
      <FindingSection title="Completeness findings" findings={report.completeness_findings} onOpenPage={onOpenPage} />
      <FindingSection title="Independently discovered findings" findings={report.open_ended_findings || []} onOpenPage={onOpenPage} />
      {report.incomplete_coverage ? (
        <Section title="Coverage">
          <p>Required criterion coverage is incomplete.</p>
        </Section>
      ) : null}
      {view.company_policy_evaluations?.length ? (
        <Section title="Company-policy outcomes">
          {view.company_policy_evaluations.map((item) => (
            <p key={item}>{item}</p>
          ))}
        </Section>
      ) : null}
      <Section title="Unresolved issues">
        {report.unresolved_findings.length ? (
          report.unresolved_findings.map((finding) => <p key={finding.finding_id}>{finding.title}</p>)
        ) : (
          <p className="muted">None recorded.</p>
        )}
      </Section>
      <Section title="Recorded human decisions">
        {report.human_decisions.length ? (
          report.human_decisions.map((decision) => (
            <p key={decision.review_id}>
              {decision.decision_type.replaceAll("_", " ")}
              {decision.selected_interpretation ? ` — ${decision.selected_interpretation}` : ""}
            </p>
          ))
        ) : (
          <p className="muted">None recorded.</p>
        )}
      </Section>
      <Section title="Evidence citations">
        {(view.evidence_references || []).map((item) => (
          <p key={item} className="quote">
            {item}
          </p>
        ))}
      </Section>
      {text ? (
        <Section title="Readable report">
          <pre style={{ whiteSpace: "pre-wrap", fontFamily: "inherit" }}>{text}</pre>
        </Section>
      ) : null}
    </div>
  );
}

function supportedRisks(view: ReportViewData): Finding[] {
  const ids = new Set(view.risk_detail?.supported_risk_ids || []);
  return view.report.legal_risk_findings.filter((finding) => ids.has(finding.finding_id));
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section style={{ marginBottom: 22 }}>
      <h2 className="panel-title">{title}</h2>
      {children}
    </section>
  );
}

function FindingSection({
  title,
  findings,
  onOpenPage,
}: {
  title: string;
  findings: Finding[];
  onOpenPage: (page: number) => void;
}) {
  return (
    <Section title={title}>
      {findings.length ? (
        findings.map((finding) => (
          <article key={finding.finding_id} style={{ marginBottom: 12 }}>
            <p>
              <strong>{finding.title}</strong> · {finding.status.replaceAll("_", " ")}
            </p>
            <p>{finding.observation}</p>
            {finding.evidence[0] ? (
              <button type="button" className="linkish" onClick={() => onOpenPage(finding.evidence[0].page_number)}>
                Page {finding.evidence[0].page_number}
              </button>
            ) : null}
          </article>
        ))
      ) : (
        <p className="muted">None recorded.</p>
      )}
    </Section>
  );
}
