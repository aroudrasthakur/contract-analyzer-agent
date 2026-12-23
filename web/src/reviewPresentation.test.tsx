import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import FindingsPanel from "./FindingsPanel";
import StatusLabel from "./StatusLabel";
import type { Finding } from "./types";

describe("review presentation", () => {
  it("distinguishes pending analysis from an empty completed review", () => {
    const openPage = vi.fn();
    expect(renderToStaticMarkup(<FindingsPanel findings={[]} running onOpenPage={openPage} />))
      .toContain("Findings will appear as the review progresses.");
    expect(renderToStaticMarkup(<FindingsPanel findings={[]} onOpenPage={openPage} />))
      .toContain("No findings recorded.");
  });

  it("shows the evidence for a finding opened from rule coverage", () => {
    const finding: Finding = {
      finding_id: "f1", rule_id: "R1", title: "Payment deadline",
      status: "AMBIGUOUS", severity: "MEDIUM", observation: "The deadline is unclear.",
      reasoning: "The wording allows two interpretations.", category: "financial",
      evidence: [{ page_number: 3, section_id: "2.1", exact_quote: "Payment is due upon acceptance." }],
    };
    const markup = renderToStaticMarkup(
      <FindingsPanel findings={[finding]} initialOpenId="f1" onOpenPage={vi.fn()} />,
    );
    expect(markup).toContain('aria-expanded="true"');
    expect(markup).toContain("Contract evidence");
    expect(markup).toContain("Payment is due upon acceptance.");
    expect(markup).toContain("Page 3");
  });

  it("shows classification, verification, and interpretation as independent fields", () => {
    const finding: Finding = {
      finding_id: "f2", rule_id: "FIN-02", title: "Conflicting payment deadlines",
      status: "AMBIGUOUS", severity: "MEDIUM", observation: "Two deadlines are stated.",
      reasoning: "Both quotations match the source.", category: "financial",
      verification_status: "SUPPORTED", interpretation_status: "UNRESOLVED",
      human_resolution: "PENDING",
      evidence: [{ page_number: 1, exact_quote: "within 30 calendar days of receipt." }],
    };
    const markup = renderToStaticMarkup(
      <FindingsPanel findings={[finding]} initialOpenId="f2" onOpenPage={vi.fn()} />,
    );
    expect(markup).toContain("Ambiguous");
    expect(markup).toContain("Supported");
    expect(markup).toContain("Unresolved interpretation");
    expect(markup).toContain("PENDING");
  });

  it("renders a readable review-required status, not just a color", () => {
    const markup = renderToStaticMarkup(<StatusLabel status="AWAITING_HUMAN" />);
    expect(markup).toContain("tone-attention");
    expect(markup).toContain("Review required");
  });
});
