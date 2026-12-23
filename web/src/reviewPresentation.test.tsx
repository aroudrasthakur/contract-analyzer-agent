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
      verification_status: "SUPPORTED",
      interpretation_status: "UNRESOLVED",
      human_resolution: "UNRESOLVED",
      affected_parties: ["Northbridge Analytics LLC"],
      evidence: [{ page_number: 3, section_id: "2.1", exact_quote: "Payment is due upon acceptance.", citation_match: "EXACT" }],
    };
    const markup = renderToStaticMarkup(
      <FindingsPanel findings={[finding]} initialOpenId="f1" onOpenPage={vi.fn()} />,
    );
    expect(markup).toContain('aria-expanded="true"');
    expect(markup).toContain("Contract evidence");
    expect(markup).toContain("Payment is due upon acceptance.");
    expect(markup).toContain("Page 3");
    expect(markup).toContain("Classification.");
    expect(markup).toContain("Semantic verification.");
    expect(markup).toContain("Supported");
    expect(markup).toContain("Citation validity.");
    expect(markup).toContain("Exact");
    expect(markup).toContain("Interpretation status.");
    expect(markup).toContain("Unresolved");
    expect(markup).toContain("Human resolution.");
    expect(markup).toContain("Northbridge Analytics LLC");
  });

  it("renders a readable review-required status, not just a color", () => {
    const markup = renderToStaticMarkup(<StatusLabel status="AWAITING_HUMAN" />);
    expect(markup).toContain("tone-attention");
    expect(markup).toContain("Review required");
  });
});
