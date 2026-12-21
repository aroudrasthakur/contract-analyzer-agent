import { FormEvent, useMemo, useState } from "react";
import type { ResumeDecision } from "./api";
import { formatWhen } from "./format";
import { askedQuestion, issueLabel, remainingInformation, reviewQuotes } from "./humanReviewFields";
import type { DecisionType, HumanDecision, HumanReviewPackage } from "./types";

interface DraftDecision {
  mode: DecisionType | null;
  selected: string;
  provided: string;
  justification: string;
}

interface Props {
  items: HumanReviewPackage[];
  decisions: HumanDecision[];
  allItems: HumanReviewPackage[];
  onOpenPage: (page: number) => void;
  onSubmitDecisions: (decisions: ResumeDecision[]) => Promise<void>;
  canSubmit: boolean;
  submitting: boolean;
}

const EMPTY_DRAFT: DraftDecision = {
  mode: null,
  selected: "",
  provided: "",
  justification: "",
};

function draftReady(item: HumanReviewPackage, draft: DraftDecision): boolean {
  if (!draft.mode) return false;
  if (draft.mode === "LEAVE_UNRESOLVED") return true;
  if (!draft.justification.trim()) return false;
  if (draft.mode === "ACCEPT_INTERPRETATION") {
    return Boolean(draft.selected && item.review_item.alternative_interpretations.includes(draft.selected));
  }
  return Boolean(draft.provided.trim());
}

function toResumeDecision(
  item: HumanReviewPackage,
  draft: DraftDecision,
  reviewer: string,
): ResumeDecision {
  const mode = draft.mode as DecisionType;
  return {
    review_id: item.review_item.review_id,
    decision_type: mode,
    selected_interpretation:
      mode === "ACCEPT_INTERPRETATION"
        ? draft.selected
        : mode === "PROVIDE_INTERPRETATION"
          ? draft.provided.trim()
          : null,
    justification: draft.justification.trim(),
    reviewer,
  };
}

export default function HumanReview({
  items,
  decisions,
  allItems,
  onOpenPage,
  onSubmitDecisions,
  canSubmit,
  submitting,
}: Props) {
  const [drafts, setDrafts] = useState<Record<string, DraftDecision>>({});
  const [reviewer, setReviewer] = useState("");
  const [error, setError] = useState<string | null>(null);

  const readyCount = useMemo(
    () => items.filter((item) => draftReady(item, drafts[item.review_item.review_id] || EMPTY_DRAFT)).length,
    [drafts, items],
  );
  const packageReady = items.length > 0 && readyCount === items.length && Boolean(reviewer.trim());

  const updateDraft = (reviewId: string, patch: Partial<DraftDecision>) => {
    setDrafts((current) => ({
      ...current,
      [reviewId]: { ...(current[reviewId] || EMPTY_DRAFT), ...patch },
    }));
  };

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!canSubmit || submitting || !packageReady) return;
    setError(null);
    try {
      await onSubmitDecisions(
        items.map((item) =>
          toResumeDecision(item, drafts[item.review_item.review_id] || EMPTY_DRAFT, reviewer.trim()),
        ),
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "The review decisions could not be recorded.");
    }
  };

  if (!items.length && !decisions.length) {
    return <p className="muted" style={{ padding: 16 }}>No human review is pending.</p>;
  }

  return (
    <div className="review-package">
      {items.length > 0 && !canSubmit ? (
        <p className="muted" role="status">
          {submitting ? "Submitting review…" : "Waiting for a confirmed human-review checkpoint. Decisions are temporarily unavailable."}
        </p>
      ) : null}
      {items.length > 0 ? (
        <form onSubmit={(event) => void submit(event)}>
          <header className="review-package-heading">
            <h2 className="panel-title">Human review package</h2>
            <p className="muted">
              Answer every question below, then submit the complete set of decisions together.
            </p>
            <p className="meta">{readyCount} of {items.length} questions answered</p>
          </header>
          {items.map((item, index) => (
            <ReviewCard
              key={item.review_item.review_id}
              index={index}
              total={items.length}
              item={item}
              draft={drafts[item.review_item.review_id] || EMPTY_DRAFT}
              onOpenPage={onOpenPage}
              onChange={(patch) => updateDraft(item.review_item.review_id, patch)}
              disabled={!canSubmit || submitting}
            />
          ))}
          <section className="review-submit-box">
            <h3>Submit all decisions</h3>
            <p className="muted">One submission records every answer and returns the package to the review agent.</p>
            <label className="field">
              Reviewer (required)
              <input
                required
                value={reviewer}
                onChange={(event) => setReviewer(event.target.value)}
                disabled={!canSubmit || submitting}
              />
            </label>
            {error ? <p className="error" role="alert">{error}</p> : null}
            <button type="submit" className="btn primary" disabled={!packageReady || !canSubmit || submitting}>
              {submitting ? "Submitting review…" : "Submit review"}
            </button>
          </section>
        </form>
      ) : null}
      {decisions.length ? (
        <section className="review-recorded">
          <h2 className="panel-title">Recorded decisions</h2>
          {decisions.map((decision) => (
            <article key={decision.review_id} className="review-card">
              <p>
                <strong>{allItems.find((item) => item.review_item.review_id === decision.review_id)?.review_item.title || decision.review_id}</strong>
              </p>
              <p className="meta">
                {decision.decision_type.replaceAll("_", " ")} · {decision.reviewer} · {formatWhen(decision.timestamp)}
              </p>
              {decision.selected_interpretation ? <p>{decision.selected_interpretation}</p> : null}
              <p className="muted">{decision.justification}</p>
            </article>
          ))}
        </section>
      ) : null}
    </div>
  );
}

function ReviewCard({
  index,
  total,
  item,
  draft,
  onOpenPage,
  onChange,
  disabled,
}: {
  index: number;
  total: number;
  item: HumanReviewPackage;
  draft: DraftDecision;
  onOpenPage: (page: number) => void;
  onChange: (patch: Partial<DraftDecision>) => void;
  disabled: boolean;
}) {
  const interpretations = item.review_item.alternative_interpretations || [];
  const quotes = reviewQuotes(item);
  const question = askedQuestion(item);
  const extras = remainingInformation(item, question);
  const interpretationDetails = item.interpretations.length
    ? item.interpretations
    : interpretations.map((text) => ({ text, consequences: "", evidence: [] }));

  return (
    <article className="review-card">
      <p className="meta">Question {index + 1} of {total}</p>
      <h3 className="review-card-title">{item.review_item.title}</h3>
      <p className="meta">
        {issueLabel(item.review_item.issue_type)} · {item.severity} severity
        {item.review_item.related_rule_ids.length ? ` · Rules ${item.review_item.related_rule_ids.join(", ")}` : ""}
        {item.affected_parties.length ? ` · ${item.affected_parties.join(", ")}` : ""}
      </p>

      <section className="review-question-box">
        <h4>Question</h4>
        <p>{question}</p>
      </section>

      {item.review_item.explanation ? (
        <section className="review-context-box">
          <h4>Why this needs a decision</h4>
          <p>{item.review_item.explanation}</p>
        </section>
      ) : null}

      <section className="review-evidence-box">
        <h4>Evidence</h4>
        {quotes.length ? (
          <div className={quotes.length > 1 ? "evidence-compare" : ""}>
            {quotes.map((quote, quoteIndex) => (
              <blockquote className="quote review-evidence-quote" key={`${quote.page_number}-${quoteIndex}`}>
                <button type="button" onClick={() => onOpenPage(quote.page_number)}>
                  Page {quote.page_number}
                  {quote.section_id ? ` · Section ${quote.section_id}` : ""}
                </button>
                <div>{quote.exact_quote}</div>
              </blockquote>
            ))}
          </div>
        ) : (
          <p className="muted">No exact quotation was attached to this question.</p>
        )}
      </section>

      {interpretationDetails.length ? (
        <section className="review-interpretations-box">
          <h4>Competing interpretations</h4>
          {interpretationDetails.map((option) => (
            <div className="review-interpretation" key={option.text}>
              <p>{option.text}</p>
              {option.consequences ? <p className="muted">{option.consequences}</p> : null}
            </div>
          ))}
        </section>
      ) : null}

      {item.review_item.implications ? (
        <section className="review-context-box">
          <h4>Practical consequences</h4>
          <p>{item.review_item.implications}</p>
        </section>
      ) : null}

      {extras.length ? (
        <section className="review-context-box">
          <h4>Information needed</h4>
          <ul>
            {extras.map((entry) => <li key={entry}>{entry}</li>)}
          </ul>
        </section>
      ) : null}

      {item.rule_criteria.length > 0 && (
        <details className="review-rules">
          <summary>Relevant rule criteria</summary>
          {item.rule_criteria.map((rule) => (
            <div key={rule.rule_id}>
              <strong>{rule.rule_id}: {rule.name}</strong>
              <ul>{rule.criteria.map((criterion, criterionIndex) => <li key={criterionIndex}>{criterion}</li>)}</ul>
            </div>
          ))}
        </details>
      )}

      <fieldset className="review-decision-fields" disabled={disabled}>
        <legend>Your decision</legend>
        <div className="row">
          <button type="button" aria-pressed={draft.mode === "ACCEPT_INTERPRETATION"} className={draft.mode === "ACCEPT_INTERPRETATION" ? "btn primary" : "btn"} onClick={() => onChange({ mode: "ACCEPT_INTERPRETATION" })} disabled={!interpretations.length}>
            Accept an interpretation
          </button>
          <button type="button" aria-pressed={draft.mode === "PROVIDE_INTERPRETATION"} className={draft.mode === "PROVIDE_INTERPRETATION" ? "btn primary" : "btn"} onClick={() => onChange({ mode: "PROVIDE_INTERPRETATION" })}>
            Provide an interpretation
          </button>
          <button type="button" aria-pressed={draft.mode === "LEAVE_UNRESOLVED"} className={draft.mode === "LEAVE_UNRESOLVED" ? "btn primary" : "btn"} onClick={() => onChange({ mode: "LEAVE_UNRESOLVED" })}>
            Leave unresolved
          </button>
        </div>
        {draft.mode === "ACCEPT_INTERPRETATION" ? (
          <label className="field">
            Interpretation
            <select aria-label="Interpretation" value={draft.selected} onChange={(event) => onChange({ selected: event.target.value })} required>
              <option value="" disabled>Choose an interpretation</option>
              {interpretations.map((text) => (
                <option key={text} value={text}>
                  {text}
                </option>
              ))}
            </select>
          </label>
        ) : null}
        {draft.mode === "PROVIDE_INTERPRETATION" ? (
          <label className="field">
            Interpretation
            <textarea required value={draft.provided} onChange={(event) => onChange({ provided: event.target.value })} rows={3} />
          </label>
        ) : null}
        <label className="field">
          Justification {draft.mode === "LEAVE_UNRESOLVED" ? "(optional)" : "(required)"}
          <textarea required={draft.mode !== "LEAVE_UNRESOLVED" && draft.mode !== null} value={draft.justification} onChange={(event) => onChange({ justification: event.target.value })} rows={3} />
        </label>
      </fieldset>
    </article>
  );
}
