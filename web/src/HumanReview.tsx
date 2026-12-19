import { useState } from "react";
import { resumeAnalysis } from "./api";
import type { HumanDecision, HumanReviewPackage } from "./types";

interface Props {
  analysisId: string;
  items: HumanReviewPackage[];
  decisions: HumanDecision[];
  onOpenPage: (page: number) => void;
  onSubmitted: () => void;
}

export default function HumanReview({
  analysisId,
  items,
  decisions,
  onOpenPage,
  onSubmitted,
}: Props) {
  if (!items.length && !decisions.length) {
    return <p className="muted" style={{ padding: 16 }}>No human review is pending.</p>;
  }

  return (
    <div style={{ padding: "12px 16px 24px" }}>
      {items.map((item) => (
        <ReviewCard
          key={item.review_item.review_id}
          analysisId={analysisId}
          item={item}
          onOpenPage={onOpenPage}
          onSubmitted={onSubmitted}
        />
      ))}
      {decisions.length ? (
        <section>
          <h2 className="panel-title">Recorded decisions</h2>
          {decisions.map((decision) => (
            <article key={decision.review_id} style={{ marginBottom: 16 }}>
              <p>
                <strong>{decision.decision_type.replaceAll("_", " ")}</strong>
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
  analysisId,
  item,
  onOpenPage,
  onSubmitted,
}: {
  analysisId: string;
  item: HumanReviewPackage;
  onOpenPage: (page: number) => void;
  onSubmitted: () => void;
}) {
  const interpretations = item.review_item.alternative_interpretations || [];
  const [mode, setMode] = useState<"ACCEPT_INTERPRETATION" | "PROVIDE_INTERPRETATION" | "LEAVE_UNRESOLVED">(
    interpretations.length ? "ACCEPT_INTERPRETATION" : "PROVIDE_INTERPRETATION",
  );
  const [selected, setSelected] = useState(interpretations[0] || "");
  const [provided, setProvided] = useState("");
  const [justification, setJustification] = useState("");
  const [reviewer, setReviewer] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const quotes = item.evidence_details.length
    ? item.evidence_details
    : item.review_item.evidence.map((ev) => ({
        section_id: ev.section_id || "",
        page_number: ev.page_number,
        exact_quote: ev.exact_quote,
      }));

  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      await resumeAnalysis(analysisId, {
        review_id: item.review_item.review_id,
        decision_type: mode,
        selected_interpretation:
          mode === "ACCEPT_INTERPRETATION"
            ? selected
            : mode === "PROVIDE_INTERPRETATION"
              ? provided
              : null,
        justification,
        reviewer,
      });
      onSubmitted();
    } catch (err) {
      setError(err instanceof Error ? err.message : "The decision could not be recorded.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <article style={{ marginBottom: 28 }}>
      <h2 className="panel-title">{item.review_item.title}</h2>
      <p className="meta">
        Rules {item.review_item.related_rule_ids.join(", ") || "—"}
        {item.affected_parties.length ? ` · ${item.affected_parties.join(", ")}` : ""}
      </p>
      <p>{item.review_item.explanation}</p>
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
      {item.interpretations.length ? (
        <div>
          <p>
            <strong>Competing interpretations</strong>
          </p>
          {item.interpretations.map((option) => (
            <p key={option.text}>
              {option.text}
              {option.consequences ? <span className="muted"> — {option.consequences}</span> : null}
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
      <div className="row">
        <button type="button" className={mode === "ACCEPT_INTERPRETATION" ? "btn primary" : "btn"} onClick={() => setMode("ACCEPT_INTERPRETATION")} disabled={!interpretations.length}>
          Accept an interpretation
        </button>
        <button type="button" className={mode === "PROVIDE_INTERPRETATION" ? "btn primary" : "btn"} onClick={() => setMode("PROVIDE_INTERPRETATION")}>
          Provide an interpretation
        </button>
        <button type="button" className={mode === "LEAVE_UNRESOLVED" ? "btn primary" : "btn"} onClick={() => setMode("LEAVE_UNRESOLVED")}>
          Leave unresolved
        </button>
      </div>
      {mode === "ACCEPT_INTERPRETATION" ? (
        <label className="field">
          Interpretation
          <select value={selected} onChange={(event) => setSelected(event.target.value)}>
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
          Interpretation
          <textarea value={provided} onChange={(event) => setProvided(event.target.value)} rows={3} />
        </label>
      ) : null}
      <label className="field">
        Justification
        <textarea value={justification} onChange={(event) => setJustification(event.target.value)} rows={3} />
      </label>
      <label className="field">
        Reviewer
        <input value={reviewer} onChange={(event) => setReviewer(event.target.value)} />
      </label>
      {error ? <p className="error">{error}</p> : null}
      <button type="button" className="btn primary" onClick={() => void submit()} disabled={busy}>
        {busy ? "Submitting decision…" : "Submit decision"}
      </button>
    </article>
  );
}
