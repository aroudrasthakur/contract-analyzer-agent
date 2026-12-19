import { useState } from "react";
import type { ResumeDecision } from "./api";
import { formatWhen } from "./format";
import type { DecisionType, HumanDecision, HumanReviewPackage } from "./types";

interface Props {
  items: HumanReviewPackage[];
  decisions: HumanDecision[];
  allItems: HumanReviewPackage[];
  onOpenPage: (page: number) => void;
  onSubmitDecision: (decision: ResumeDecision) => Promise<void>;
  canSubmit: boolean;
  submitting: boolean;
}

export default function HumanReview({
  items,
  decisions,
  allItems,
  onOpenPage,
  onSubmitDecision,
  canSubmit,
  submitting,
}: Props) {
  if (!items.length && !decisions.length) {
    return <p className="muted" style={{ padding: 16 }}>No human review is pending.</p>;
  }

  return (
    <div style={{ padding: "12px 16px 24px" }}>
      {items.length > 0 && !canSubmit ? (
        <p className="muted" role="status">
          {submitting ? "Submitting decision…" : "Waiting for a confirmed human-review checkpoint. Decisions are temporarily unavailable."}
        </p>
      ) : null}
      {items.map((item) => (
        <ReviewCard
          key={item.review_item.review_id}
          item={item}
          onOpenPage={onOpenPage}
          onSubmitDecision={onSubmitDecision}
          canSubmit={canSubmit}
          submitting={submitting}
        />
      ))}
      {decisions.length ? (
        <section>
          <h2 className="panel-title">Recorded decisions</h2>
          {decisions.map((decision) => (
            <article key={decision.review_id} style={{ marginBottom: 16 }}>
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
  item,
  onOpenPage,
  onSubmitDecision,
  canSubmit,
  submitting,
}: {
  item: HumanReviewPackage;
  onOpenPage: (page: number) => void;
  onSubmitDecision: (decision: ResumeDecision) => Promise<void>;
  canSubmit: boolean;
  submitting: boolean;
}) {
  const interpretations = item.review_item.alternative_interpretations || [];
  const missingInformation = item.review_item.issue_type === "MISSING_INFORMATION";
  const [mode, setMode] = useState<DecisionType | null>(null);
  const [selected, setSelected] = useState("");
  const [provided, setProvided] = useState("");
  const [justification, setJustification] = useState("");
  const [reviewer, setReviewer] = useState("");
  const [error, setError] = useState<string | null>(null);

  const quotes = item.evidence_details.length
    ? item.evidence_details
    : item.review_item.evidence.map((ev) => ({
        section_id: ev.section_id || "",
        page_number: ev.page_number,
        exact_quote: ev.exact_quote,
      }));

  const decisionReady = Boolean(
    mode && reviewer.trim() &&
    (mode === "LEAVE_UNRESOLVED" ||
      (justification.trim() &&
        (mode === "ACCEPT_INTERPRETATION"
          ? selected && interpretations.includes(selected)
          : provided.trim()))),
  );

  const submit = async () => {
    if (!canSubmit || submitting || !decisionReady || !mode) return;
    setError(null);
    try {
      await onSubmitDecision({
        review_id: item.review_item.review_id,
        decision_type: mode,
        selected_interpretation:
          mode === "ACCEPT_INTERPRETATION"
            ? selected
            : mode === "PROVIDE_INTERPRETATION"
              ? provided.trim()
              : null,
        justification: justification.trim(),
        reviewer: reviewer.trim(),
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "The decision could not be recorded.");
    }
  };

  return (
    <article style={{ marginBottom: 28 }}>
      <h2 className="panel-title">{item.review_item.title}</h2>
      <p className="meta">
        {item.severity} severity · Rules {item.review_item.related_rule_ids.join(", ") || "Not recorded"}
        {item.affected_parties.length ? ` · ${item.affected_parties.join(", ")}` : ""}
      </p>
      <p>{item.review_item.explanation}</p>
      {item.review_item.related_sections.length > 0 && (
        <p className="meta">Sections: {item.review_item.related_sections.join(", ")}</p>
      )}
      {item.rule_criteria.length > 0 && (
        <details>
          <summary>Relevant rule criteria</summary>
          {item.rule_criteria.map((rule) => (
            <div key={rule.rule_id}>
              <strong>{rule.rule_id}: {rule.name}</strong>
              <ul>{rule.criteria.map((criterion, index) => <li key={index}>{criterion}</li>)}</ul>
            </div>
          ))}
        </details>
      )}
      <div className={quotes.length > 1 ? "evidence-compare" : ""}>
        {quotes.map((quote, index) => (
          <blockquote className="quote" key={`${quote.page_number}-${index}`}>
            <button type="button" onClick={() => onOpenPage(quote.page_number)}>
              Page {quote.page_number}
              {quote.section_id ? ` · Section ${quote.section_id}` : ""}
            </button>
            <div>{quote.exact_quote}</div>
          </blockquote>
        ))}
      </div>
      {!missingInformation && item.interpretations.length ? (
        <div>
          <p>
            <strong>Competing interpretations</strong>
          </p>
          {item.interpretations.map((option) => (
            <p key={option.text}>
              {option.text}
              {option.consequences ? <span className="muted"> · {option.consequences}</span> : null}
            </p>
          ))}
        </div>
      ) : null}
      {item.review_item.implications ? (
        <p>
          <strong>Practical consequences.</strong> {item.review_item.implications}
        </p>
      ) : null}
      {item.remaining_unavailable_information.length ? (
        <p>
          <strong>Missing information.</strong> {item.remaining_unavailable_information.join("; ")}
        </p>
      ) : null}
      <p>
        <strong>Clarification.</strong> {item.question}
      </p>
      <fieldset className="review-decision-fields" disabled={!canSubmit || submitting}>
        <legend className="meta">Your decision</legend>
        <div className="row">
          {!missingInformation && <button type="button" aria-pressed={mode === "ACCEPT_INTERPRETATION"} className={mode === "ACCEPT_INTERPRETATION" ? "btn primary" : "btn"} onClick={() => setMode("ACCEPT_INTERPRETATION")} disabled={!interpretations.length}>
            Accept an interpretation
          </button>}
          <button type="button" aria-pressed={mode === "PROVIDE_INTERPRETATION"} className={mode === "PROVIDE_INTERPRETATION" ? "btn primary" : "btn"} onClick={() => setMode("PROVIDE_INTERPRETATION")}>
            {missingInformation ? "Provide missing information" : "Provide an interpretation"}
          </button>
          <button type="button" aria-pressed={mode === "LEAVE_UNRESOLVED"} className={mode === "LEAVE_UNRESOLVED" ? "btn primary" : "btn"} onClick={() => setMode("LEAVE_UNRESOLVED")}>
            Leave unresolved
          </button>
        </div>
        {mode === "ACCEPT_INTERPRETATION" ? (
          <label className="field">
            Interpretation
            <select aria-label="Interpretation" value={selected} onChange={(event) => setSelected(event.target.value)} required>
              <option value="" disabled>Choose an interpretation</option>
              {interpretations.map((text) => (
                <option key={text} value={text}>
                  {text}
                </option>
              ))}
            </select>
          </label>
        ) : null}
        {mode === "PROVIDE_INTERPRETATION" ? (
          <label className="field">
            {missingInformation ? "Missing information" : "Interpretation"}
            <textarea required value={provided} onChange={(event) => setProvided(event.target.value)} rows={3} />
          </label>
        ) : null}
        <label className="field">
          Justification {mode === "LEAVE_UNRESOLVED" ? "(optional)" : "(required)"}
          <textarea required={mode !== "LEAVE_UNRESOLVED"} value={justification} onChange={(event) => setJustification(event.target.value)} rows={3} />
        </label>
        <label className="field">
          Reviewer (required)
          <input required value={reviewer} onChange={(event) => setReviewer(event.target.value)} />
        </label>
        {error ? <p className="error" role="alert">{error}</p> : null}
        <button type="button" className="btn primary" onClick={() => void submit()} disabled={!decisionReady || !canSubmit || submitting}>
          {submitting ? "Submitting decision…" : "Submit decision"}
        </button>
      </fieldset>
    </article>
  );
}
