import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import ReportView from "./ReportView";
import type { ReportView as ReportViewData } from "./types";

const view: ReportViewData = {
  report: {
    analysis_id: "analysis_test",
    filename: "services.pdf",
    classification: {
      primary_type: "SOFTWARE_AS_A_SERVICE_AGREEMENT",
      confidence: "HIGH",
      explanation: "The agreement covers hosted services.",
    },
    executive_summary: "Contract type: SOFTWARE_AS_A_SERVICE_AGREEMENT (confidence: HIGH). The payment deadline is inconsistent.",
    financial_findings: [
      {
        finding_id: "F-002",
        rule_id: "FIN-01",
        title: "Conflicting invoice due dates",
        observation: "Two due dates are stated.",
        status: "RISK_IDENTIFIED",
        severity: "HIGH",
        reasoning: "Sections 3.3 and 9.1 conflict.",
        evidence: [{ page_number: 1, exact_quote: "within 30 calendar days of receipt." }],
      },
    ],
    obligations_findings: [],
    legal_risk_findings: [],
    lifecycle_findings: [],
    completeness_findings: [],
    unresolved_findings: [],
    human_decisions: [],
    extraction_warnings: [],
    execution_metrics: { llm_calls: 5 },
    overall_analysis_status: "COMPLETE_WITH_UNRESOLVED_ISSUES",
    rule_coverage: [{ rule_id: "FIN-01", evaluated: true, finding_ids: ["F-002"], status_summary: "evaluated" }],
  },
  run_status: "COMPLETE",
  parties: ["Northbridge Analytics LLC", "Helio Retail Inc."],
  purpose_and_scope: "Hosted software services.",
  calculations: ["F-001: multiply -> 204000"],
  risk_detail: {
    supported_risk_ids: ["F-002"],
    partially_supported_risk_ids: [],
    unsupported_claim_ids: [],
    unresolved_ambiguity_ids: ["F-009"],
    overall_level: "NONE",
    highest_unresolved_severity: "HIGH",
    unresolved_severity_finding_ids: ["F-009"],
  },
};

describe("report presentation", () => {
  it("renders extracted report fields in boxes and hides JSON and the readable dump", () => {
    const markup = renderToStaticMarkup(
      <ReportView
        view={view}
        text={"CONTRACT ANALYSIS REPORT\n1. Contract identification"}
        onDownloadText={vi.fn()}
        onOpenPage={vi.fn()}
      />,
    );
    expect(markup).toContain("Read report");
    expect(markup).toContain("Conflicting invoice due dates");
    expect(markup).toContain("High severity");
    expect(markup).toContain("sev-box-HIGH");
    expect(markup).toContain("Northbridge Analytics LLC");
    expect(markup).toContain("Helio Retail Inc.");
    expect(markup).toContain("Highest substantiated commercial risk");
    expect(markup).toContain("Highest unresolved material issue");
    expect(markup).toContain("Rule coverage records whether rules were evaluated");
    expect(markup).toContain("Complete with unresolved issues");
    expect(markup).toContain("within 30 calendar days of receipt.");
    expect(markup).toContain("Software as a service agreement");
    expect(markup).not.toContain("SOFTWARE_AS_A_SERVICE_AGREEMENT");
    expect(markup).toContain("confidence: High");
    expect(markup).not.toContain("Download JSON");
    expect(markup).not.toContain("{\"llm_calls\"");
    expect(markup).not.toContain("CONTRACT ANALYSIS REPORT");
    expect(markup).not.toContain("Readable report");
  });
});
