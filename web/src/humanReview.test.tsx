import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import HumanReview from "./HumanReview";
import { askedQuestion, remainingInformation } from "./humanReviewFields";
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
  remaining_unavailable_information: ["Which trigger applies?"],
  page_numbers: [3], affected_parties: ["Customer"],
  question: "Which interpretation of the cited passages has been authorized, or what additional information resolves 'Payment deadline'?",
  severity: "HIGH", interpretations: [], additional_information: ["Which trigger applies?"],
};

const second: HumanReviewPackage = {
  ...item,
  review_item: { ...item.review_item, review_id: "r2", title: "Notice period" },
  additional_information: ["Which notice period applies?"],
  remaining_unavailable_information: ["Which notice period applies?"],
};

const missingExhibit: HumanReviewPackage = {
  ...item,
  review_item: { ...item.review_item, review_id: "r3", title: "Missing exhibit" },
  additional_information: [
    "Exhibit C / Security Schedule and its detailed technical controls.",
    "Please provide Exhibit C (Security Schedule) so the technical controls can be reviewed.",
  ],
  remaining_unavailable_information: [
    "Exhibit C / Security Schedule and its detailed technical controls.",
    "Please provide Exhibit C (Security Schedule) so the technical controls can be reviewed.",
  ],
};

function markup(canSubmit: boolean, submitting = false, items: HumanReviewPackage[] = [item]) {
  return renderToStaticMarkup(<HumanReview items={items} allItems={items} decisions={[]}
    canSubmit={canSubmit} submitting={submitting} onOpenPage={vi.fn()} onSubmitDecisions={vi.fn()} />);
}

describe("human review input", () => {
  it("asks the specific package question and shows evidence in labeled boxes", () => {
    const rendered = markup(true);
    expect(askedQuestion(item)).toBe("Which trigger applies?");
    expect(remainingInformation(item, askedQuestion(item))).toEqual([]);
    expect(rendered).toContain("Question");
    expect(rendered).toContain("Which trigger applies?");
    expect(rendered).toContain("Evidence");
    expect(rendered).toContain("Page 3");
    expect(rendered).toContain("Payment is due upon acceptance.");
    expect(rendered).toContain("Identify the payment trigger.");
    expect(rendered).toContain('aria-pressed="false"');
    expect(rendered).toContain("Submit review");
    expect(rendered).not.toContain("Submit decision");
    expect(rendered).toMatch(/<button[^>]*disabled=""[^>]*>Submit review<\/button>/);
    expect(rendered).not.toContain("selected=\"true\"");
  });

  it("uses one submit control for the whole package", () => {
    const rendered = markup(true, false, [item, second]);
    expect(rendered.match(/Submit review/g)?.length).toBe(1);
    expect(rendered).not.toContain("Submit decision");
    expect(rendered).toContain("Question 1 of 2");
    expect(rendered).toContain("Question 2 of 2");
    expect(rendered).toContain("Which notice period applies?");
    expect(askedQuestion(missingExhibit)).toBe(
      "Please provide Exhibit C (Security Schedule) so the technical controls can be reviewed.",
    );
  });

  it("disables every decision control while the graph is not paused or a submission is active", () => {
    expect(markup(false)).toMatch(/<fieldset[^>]*disabled=""/);
    expect(markup(false, true)).toContain("Submitting review");
  });
});
