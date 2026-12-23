import { useState } from "react";
import { asRecord, humanizeToken } from "./format";
import type { AnalysisState, Evidence, Finding } from "./types";

export function evidenceForRule(
  ruleId: string,
  findings: Map<string, Finding>,
  findingIds: string[],
): Evidence[] {
  const selected = new Map<string, Finding>();
  for (const findingId of findingIds) {
    const finding = findings.get(findingId);
    if (finding) selected.set(finding.finding_id, finding);
  }
  for (const finding of findings.values()) {
    if (finding.rule_id === ruleId || finding.rule_ids?.includes(ruleId)) {
      selected.set(finding.finding_id, finding);
    }
  }
  const quotes: Evidence[] = [];
  const seen = new Set<string>();
  for (const finding of selected.values()) {
    for (const quote of [
      ...finding.evidence,
      ...(finding.related_evidence || []),
      ...(finding.conflicting_evidence || []),
    ]) {
      const key = `${quote.page_number}:${quote.exact_quote}`;
      if (!quote.exact_quote.trim() || seen.has(key)) continue;
      seen.add(key);
      quotes.push(quote);
    }
  }
  return quotes;
}

export default function CoverageView({
  state,
  onOpenFinding,
  onHighlightEvidence,
}: {
  state: AnalysisState;
  onOpenFinding: (findingId: string) => void;
  onHighlightEvidence: (quotes: Evidence[]) => void;
}) {
  const rules = state.review_rules || [];
  const applicability = asRecord(state.rule_applicability);
  const outcomes = asRecord(state.rule_outcomes);
  const findings = new Map((state.findings || []).map((item) => [item.finding_id, item]));
  const [openId, setOpenId] = useState<string | null>(null);

  if (!rules.length) {
    return <p className="muted" style={{ padding: 16 }}>Rule coverage is not available yet.</p>;
  }

  return (
    <div className="coverage-view">
      <div className="analysis-section-heading">
        <h2>Rule coverage</h2>
        <span className="meta">{rules.filter((rule) => Boolean(outcomes[rule.rule_id])).length} of {rules.length} outcomes recorded. Coverage is not contractual correctness.</span>
      </div>
      <ul className="coverage-list">
        {rules.map((rule) => {
          const assignment = applicability[rule.rule_id];
          const outcome = outcomes[rule.rule_id];
          const open = openId === rule.rule_id;
          const findingIds = outcome?.finding_ids || [];
          const quotes = evidenceForRule(rule.rule_id, findings, findingIds);
          return (
            <RuleRows
              key={rule.rule_id}
              ruleId={rule.rule_id}
              name={rule.name}
              criteria={rule.criteria}
              applicable={assignment ? (assignment.applicable ? "Applicable" : "Excluded") : "Pending"}
              reason={assignment?.applicability_reason || ""}
              classification={outcome?.classification || "UNVERIFIED"}
              notes={outcome?.notes || ""}
              findingIds={findingIds}
              findings={findings}
              quotes={quotes}
              open={open}
              onToggle={() => {
                const nextOpen = open ? null : rule.rule_id;
                setOpenId(nextOpen);
                onHighlightEvidence(nextOpen ? quotes : []);
              }}
              onOpenFinding={onOpenFinding}
              onHighlightEvidence={onHighlightEvidence}
            />
          );
        })}
      </ul>
    </div>
  );
}

function RuleRows({
  ruleId,
  name,
  criteria,
  applicable,
  reason,
  classification,
  notes,
  findingIds,
  findings,
  quotes,
  open,
  onToggle,
  onOpenFinding,
  onHighlightEvidence,
}: {
  ruleId: string;
  name: string;
  criteria: string[];
  applicable: string;
  reason: string;
  classification: string;
  notes: string;
  findingIds: string[];
  findings: Map<string, Finding>;
  quotes: Evidence[];
  open: boolean;
  onToggle: () => void;
  onOpenFinding: (findingId: string) => void;
  onHighlightEvidence: (quotes: Evidence[]) => void;
}) {
  return (
    <li className="coverage-rule">
      <button className="coverage-toggle" type="button" aria-expanded={open} onClick={onToggle}>
        <span className="coverage-rule-id tabular">{ruleId}</span>
        <span className="coverage-name">{name}</span>
        <span className="coverage-chevron" aria-hidden="true">{open ? "−" : "+"}</span>
        <span className="coverage-meta">
          <span>{applicable}</span>
          <span className={`status-${classification}`}>{humanizeToken(classification)}</span>
        </span>
      </button>
      {open ? (
        <div className="coverage-detail">
          {reason ? <p><strong>Applicability.</strong> {reason}</p> : applicable === "Excluded" ? <p>No exclusion justification recorded.</p> : null}
          {classification === "UNVERIFIED" ? (
            <p className="warning">This rule remains unresolved.</p>
          ) : null}
          {notes ? <p className="muted">{notes}</p> : null}
          <p>
            <strong>Criteria</strong>
          </p>
          <ul>
            {criteria.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
          {findingIds.length ? (
            <p>
              Associated findings:{" "}
              {findingIds.map((id) => (
                <button key={id} type="button" className="linkish" onClick={() => onOpenFinding(id)}>
                  {findings.get(id)?.title || id}{" "}
                </button>
              ))}
            </p>
          ) : (
            <p className="muted">No associated findings.</p>
          )}
          {quotes.length ? (
            <div className="coverage-evidence">
              <p><strong>Cited evidence</strong></p>
              {quotes.map((quote, index) => (
                <blockquote className="quote" key={`${quote.page_number}-${index}`}>
                  <button type="button" className="linkish" onClick={() => onHighlightEvidence([quote])}>
                    Page {quote.page_number}
                    {quote.section_id ? ` · ${quote.section_id}` : ""}
                  </button>
                  <div>{quote.exact_quote}</div>
                </blockquote>
              ))}
            </div>
          ) : (
            <p className="muted">No cited evidence for this rule.</p>
          )}
        </div>
      ) : null}
    </li>
  );
}
