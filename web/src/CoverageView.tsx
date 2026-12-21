import { useState } from "react";
import { asRecord, humanizeToken } from "./format";
import type { AnalysisState, Finding } from "./types";

export default function CoverageView({
  state,
  onOpenFinding,
}: {
  state: AnalysisState;
  onOpenFinding: (findingId: string) => void;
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
        <span className="meta">{rules.filter((rule) => Boolean(outcomes[rule.rule_id])).length} of {rules.length} outcomes recorded</span>
      </div>
      <ul className="coverage-list">
        {rules.map((rule) => {
          const assignment = applicability[rule.rule_id];
          const outcome = outcomes[rule.rule_id];
          const open = openId === rule.rule_id;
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
              findingIds={outcome?.finding_ids || []}
              findings={findings}
              open={open}
              onToggle={() => setOpenId(open ? null : rule.rule_id)}
              onOpenFinding={onOpenFinding}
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
  open,
  onToggle,
  onOpenFinding,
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
  open: boolean;
  onToggle: () => void;
  onOpenFinding: (findingId: string) => void;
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
        </div>
      ) : null}
    </li>
  );
}
