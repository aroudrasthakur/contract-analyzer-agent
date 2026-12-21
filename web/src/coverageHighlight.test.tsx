import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import CoverageView, { evidenceForRule } from "./CoverageView";
import type { AnalysisState, Finding } from "./types";

const finding: Finding = {
  finding_id: "f1",
  rule_id: "FIN-01",
  title: "Payment deadline",
  status: "AMBIGUOUS",
  severity: "MEDIUM",
  observation: "The deadline is unclear.",
  reasoning: "The wording allows two interpretations.",
  evidence: [{ page_number: 3, section_id: "2.1", exact_quote: "Payment is due upon acceptance." }],
  related_evidence: [{ page_number: 4, exact_quote: "Acceptance occurs on delivery." }],
};

describe("coverage evidence highlighting", () => {
  it("collects cited, related, and conflicting quotes for a rule", () => {
    const findings = new Map<string, Finding>([[finding.finding_id, finding]]);
    expect(evidenceForRule("FIN-01", findings, ["f1"]).map((item) => item.exact_quote)).toEqual([
      "Payment is due upon acceptance.",
      "Acceptance occurs on delivery.",
    ]);
  });

  it("renders rule coverage without requiring a finding to be opened first", () => {
    const state: AnalysisState = {
      analysis_id: "analysis_test",
      run_status: "COMPLETE",
      phase: "generate_report",
      document: null,
      findings: [finding],
      review_rules: [{ rule_id: "FIN-01", category: "financial", name: "Payment terms", criteria: ["Identify the payment deadline."] }],
      rule_outcomes: {
        "FIN-01": { rule_id: "FIN-01", classification: "AMBIGUOUS", finding_ids: ["f1"] },
      },
    };
    const markup = renderToStaticMarkup(
      <CoverageView state={state} onOpenFinding={vi.fn()} onHighlightEvidence={vi.fn()} />,
    );
    expect(markup).toContain("FIN-01");
    expect(markup).toContain("Payment terms");
    expect(markup).toContain('aria-expanded="false"');
  });
});
