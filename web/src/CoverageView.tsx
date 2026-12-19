import { useState } from "react";
import { asRecord } from "./format";
import type { AnalysisState, CriterionCoverageEntry, Finding } from "./types";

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
  const coverageEntries: CriterionCoverageEntry[] = Array.isArray(state.criterion_coverage)
    ? state.criterion_coverage
    : Object.values(state.criterion_coverage || {});
  const [openId, setOpenId] = useState<string | null>(null);

  if (!rules.length) {
    return <p className="muted" style={{ padding: 16 }}>Rule coverage is not available yet.</p>;
  }

  return (
    <table className="coverage">
      <thead>
        <tr>
          <th>Rule</th>
          <th>Name</th>
          <th>Applicability</th>
          <th>Outcome</th>
        </tr>
      </thead>
      <tbody>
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
              criterionCoverage={coverageEntries.filter((item) => item.rule_id === rule.rule_id)}
              open={open}
              onToggle={() => setOpenId(open ? null : rule.rule_id)}
              onOpenFinding={onOpenFinding}
            />
          );
        })}
      </tbody>
    </table>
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
  criterionCoverage,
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
  criterionCoverage: CriterionCoverageEntry[];
  open: boolean;
  onToggle: () => void;
  onOpenFinding: (findingId: string) => void;
}) {
  return (
    <>
      <tr>
        <td className="tabular">
          <button type="button" className="linkish" aria-expanded={open} onClick={onToggle}>
            {ruleId}
          </button>
        </td>
        <td>{name}</td>
        <td>{applicable}</td>
        <td className={`status-${classification}`}>{classification.replaceAll("_", " ")}</td>
      </tr>
      {open ? (
        <tr>
          <td colSpan={4}>
            {applicable === "Excluded" ? <p>{reason || "No exclusion justification recorded."}</p> : null}
            {classification === "UNVERIFIED" ? (
              <p className="warning">This rule remains unresolved.</p>
            ) : null}
            {notes ? <p className="muted">{notes}</p> : null}
            <p>
              <strong>Criteria</strong>
            </p>
            {criterionCoverage.length ? (
              <ul>
                {criterionCoverage.map((item) => (
                  <li key={item.criterion_id}>
                    {item.criterion_id}: {item.coverage_state.replaceAll("_", " ")}
                    {item.proposed_outcome ? ` · ${item.proposed_outcome.replaceAll("_", " ")}` : ""}
                  </li>
                ))}
              </ul>
            ) : (
              <ul>
                {criteria.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            )}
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
          </td>
        </tr>
      ) : null}
    </>
  );
}
