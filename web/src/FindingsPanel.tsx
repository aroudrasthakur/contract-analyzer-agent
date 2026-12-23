import { useEffect, useMemo, useState } from "react";
import { categoryLabel, citationValidity, humanizeToken } from "./format";
import type { Finding } from "./types";

const CATEGORIES = [
  ["all", "All findings"],
  ["financial", "Financial"],
  ["lifecycle", "Lifecycle"],
  ["obligations", "Obligations"],
  ["legal and commercial risks", "Legal and commercial risks"],
  ["completeness", "Completeness"],
  ["general contract identification", "General contract identification"],
] as const;

interface Props {
  findings: Finding[];
  onOpenPage: (page: number) => void;
  initialOpenId?: string | null;
  running?: boolean;
}

export default function FindingsPanel({ findings, onOpenPage, initialOpenId = null, running = false }: Props) {
  const [category, setCategory] = useState("all");
  const [severity, setSeverity] = useState("all");
  const [verification, setVerification] = useState("all");
  const [unresolvedOnly, setUnresolvedOnly] = useState(false);
  const [openId, setOpenId] = useState<string | null>(initialOpenId);
  useEffect(() => {
    if (initialOpenId) document.getElementById(`finding-${initialOpenId}`)?.scrollIntoView({ block: "nearest" });
  }, [initialOpenId]);

  const visible = useMemo(() => {
    return findings.filter((finding) => {
      if (category !== "all" && finding.category?.toLowerCase() !== category) return false;
      if (severity !== "all" && finding.severity !== severity) return false;
      if (verification !== "all" && (finding.verification_status || "UNCHECKED") !== verification) {
        return false;
      }
      if (
        unresolvedOnly &&
        finding.interpretation_status !== "UNRESOLVED" &&
        finding.status !== "AMBIGUOUS" &&
        finding.human_resolution !== "PENDING" &&
        finding.human_resolution !== "UNRESOLVED"
      ) {
        return false;
      }
      if (
        unresolvedOnly &&
        (finding.interpretation_status === "RESOLVED" ||
          finding.human_resolution === "ACCEPTED" ||
          finding.human_resolution === "PROVIDED")
      ) {
        return false;
      }
      return true;
    });
  }, [findings, category, severity, verification, unresolvedOnly]);

  return (
    <>
      <div className="filters" aria-label="Finding filters">
        <label className="meta">
          Category
          <select aria-label="Category" value={category} onChange={(event) => setCategory(event.target.value)}>
            {CATEGORIES.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
          </select>
        </label>
        <label className="meta">
          Severity{" "}
          <select value={severity} onChange={(event) => setSeverity(event.target.value)}>
            <option value="all">All</option>
            <option value="CRITICAL">Critical</option>
            <option value="HIGH">High</option>
            <option value="MEDIUM">Medium</option>
            <option value="LOW">Low</option>
            <option value="NONE">None</option>
          </select>
        </label>
        <label className="meta">
          Verification{" "}
          <select value={verification} onChange={(event) => setVerification(event.target.value)}>
            <option value="all">All</option>
            <option value="SUPPORTED">Supported</option>
            <option value="PARTIALLY_SUPPORTED">Partially supported</option>
            <option value="UNSUPPORTED">Unsupported</option>
            <option value="AMBIGUOUS">Ambiguous</option>
          </select>
        </label>
        <label className="meta unresolved-filter">
          <input
            type="checkbox"
            checked={unresolvedOnly}
            onChange={(event) => setUnresolvedOnly(event.target.checked)}
          />{" "}
          Unresolved ambiguity
        </label>
      </div>
      <div className="analysis-section-heading findings-heading">
        <h2>Findings</h2>
        <span className="meta">{visible.length} of {findings.length} shown</span>
      </div>
      {visible.length === 0 ? (
        <p className="muted" style={{ padding: "16px" }}>
          {findings.length ? "No findings match the selected filters." : running ? "Findings will appear as the review progresses." : "No findings recorded."}
        </p>
      ) : (
        <ul className="finding-list">
          {visible.map((finding) => {
            const page = finding.evidence[0]?.page_number;
            const section = finding.evidence[0]?.section_id;
            const open = openId === finding.finding_id;
            return (
              <li key={finding.finding_id} id={`finding-${finding.finding_id}`}>
                <button
                  type="button"
                  className="finding-row"
                  onClick={() => setOpenId(open ? null : finding.finding_id)}
                  aria-expanded={open}
                >
                  <span className="finding-title"><span>{finding.title}</span><span className="finding-chevron" aria-hidden="true">{open ? "−" : "+"}</span></span>
                  <span className="finding-meta">
                    <span>{categoryLabel(finding.category)}</span>
                    <span className={`status-${finding.status}`}>{humanizeToken(finding.status)}</span>
                    <span className={`sev-${finding.severity}`}>{humanizeToken(finding.severity)} severity</span>
                    {section ? <span>Section {section}</span> : null}
                    {page ? <span className="tabular">p. {page}</span> : null}
                    <span>{finding.verification_status ? humanizeToken(finding.verification_status) : "Not reviewed"}</span>
                  </span>
                </button>
                {open ? <FindingDetail finding={finding} onOpenPage={onOpenPage} /> : null}
              </li>
            );
          })}
        </ul>
      )}
    </>
  );
}

function FindingDetail({
  finding,
  onOpenPage,
}: {
  finding: Finding;
  onOpenPage: (page: number) => void;
}) {
  const [more, setMore] = useState(false);
  return (
    <div className="detail">
      <p>{finding.observation}</p>
      <p className="muted">{finding.reasoning}</p>
      {finding.affected_parties?.length ? (
        <p>
          <strong>Affected parties.</strong> {finding.affected_parties.join(", ")}
        </p>
      ) : null}
      <QuoteList title="Contract evidence" quotes={finding.evidence} onOpenPage={onOpenPage} />
      {finding.conflicting_evidence?.length ? (
        <QuoteList
          title="Conflicting evidence"
          quotes={finding.conflicting_evidence}
          onOpenPage={onOpenPage}
        />
      ) : null}
      {finding.related_evidence?.length ? (
        <QuoteList title="Related evidence" quotes={finding.related_evidence} onOpenPage={onOpenPage} />
      ) : null}
      <p>
        <strong>Rules.</strong> {(finding.rule_ids || [finding.rule_id]).join(", ")}
      </p>
      {finding.consequences ? (
        <p>
          <strong>Practical consequences.</strong> {finding.consequences}
        </p>
      ) : null}
      {finding.recommended_action ? (
        <p>
          <strong>Recommended clarification.</strong> {finding.recommended_action}
        </p>
      ) : null}
      <p>
        <strong>Classification.</strong> {humanizeToken(finding.status)}
      </p>
      <p>
        <strong>Severity.</strong> {humanizeToken(finding.severity)}
      </p>
      <p>
        <strong>Semantic verification.</strong> {finding.verification_status ? humanizeToken(finding.verification_status) : "Not reviewed"}
      </p>
      <p>
        <strong>Citation validity.</strong> {humanizeToken(citationValidity(finding))}
      </p>
      <p>
        <strong>Interpretation status.</strong> {humanizeToken(finding.interpretation_status || "NOT_REQUIRED")}
      </p>
      <p>
        <strong>Human resolution.</strong> {humanizeToken(finding.human_resolution || "NOT_REQUIRED")}
      </p>
      <button type="button" className="linkish" onClick={() => setMore((value) => !value)}>
        {more ? "Hide secondary fields" : "Show secondary fields"}
      </button>
      {more ? (
        <div>
          {finding.missing_information?.length ? (
            <p>
              <strong>Missing information.</strong> {finding.missing_information.join("; ")}
            </p>
          ) : null}
          {finding.alternative_interpretations?.length ? (
            <p>
              <strong>Interpretations.</strong> {finding.alternative_interpretations.join(" / ")}
            </p>
          ) : null}
          {finding.calculation_records?.length ? (
            <p>
              <strong>Calculations.</strong>{" "}
              {finding.calculation_records
                .map((item) => `${item.operation} → ${item.result} ${item.unit || ""}`.trim())
                .join("; ")}
            </p>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

function QuoteList({
  title,
  quotes,
  onOpenPage,
}: {
  title: string;
  quotes: Finding["evidence"];
  onOpenPage: (page: number) => void;
}) {
  if (!quotes.length) return null;
  return (
    <div>
      <p>
        <strong>{title}</strong>
      </p>
      {quotes.map((quote, index) => (
        <blockquote className="quote" key={`${quote.page_number}-${index}`}>
          <button type="button" onClick={() => onOpenPage(quote.page_number)}>
            Page {quote.page_number}
            {quote.section_id ? ` · ${quote.section_id}` : ""}
          </button>
          <div>{quote.exact_quote}</div>
        </blockquote>
      ))}
    </div>
  );
}
