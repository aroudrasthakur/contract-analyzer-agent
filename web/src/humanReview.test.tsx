import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import HumanReview from "./HumanReview";
import type { HumanReviewPackage } from "./types";

const item: HumanReviewPackage = {
  review_item: {
    review_id: "r1", related_finding_ids: ["f1"], related_rule_ids: ["R1"],
    issue_type: "AMBIGUITY", title: "Payment deadline", explanation: "The trigger is unclear.",
    evidence: [{ page_number: 3, section_id: "2.1", exact_quote: "Payment is due upon acceptance." }],
    related_sections: ["2.1"], alternative_interpretations: ["Invoice date", "Receipt date"],
    implications: "The due date changes.", recommended_action: "Confirm the trigger.",
  },
  evidence_details: [{ page_number: 3, section_id: "2.1", exact_quote: "Payment is due upon acceptance." }],
  rule_criteria: [{ rule_id: "R1", name: "Payment timing", criteria: ["Identify the payment trigger."] }],
  remaining_unavailable_information: [], page_numbers: [3], affected_parties: ["Customer"],
  question: "Which trigger applies?", severity: "HIGH", interpretations: [], additional_information: [],
};

function markup(canSubmit: boolean, submitting = false) {
  return renderToStaticMarkup(<HumanReview items={[item]} allItems={[item]} decisions={[]}
    canSubmit={canSubmit} submitting={submitting} onOpenPage={vi.fn()} onSubmitDecision={vi.fn()} />);
}

describe("human review input", () => {
  it("does not enable an implicit interpretation and displays source evidence", () => {
    const rendered = markup(true);
    expect(rendered).toContain("Page 3");
    expect(rendered).toContain("Identify the payment trigger.");
    expect(rendered).toContain('aria-pressed="false"');
    expect(rendered).toMatch(/<button[^>]*disabled=""[^>]*>Submit decision<\/button>/);
    expect(rendered).not.toContain("selected=\"true\"");
  });

  it("disables every decision control while the graph is not paused or a submission is active", () => {
    expect(markup(false)).toMatch(/<fieldset[^>]*disabled=""/);
    expect(markup(false, true)).toContain("Submitting decision");
  });
});
