import type { HumanReviewPackage } from "./types";

export interface ReviewQuote {
  section_id: string;
  page_number: number;
  exact_quote: string;
}

export function reviewQuotes(item: HumanReviewPackage): ReviewQuote[] {
  if (item.evidence_details.length) {
    return item.evidence_details.map((quote) => ({
      section_id: quote.section_id || "",
      page_number: quote.page_number,
      exact_quote: quote.exact_quote,
    }));
  }
  return item.review_item.evidence.map((quote) => ({
    section_id: quote.section_id || "",
    page_number: quote.page_number,
    exact_quote: quote.exact_quote,
  }));
}

function uniqueTexts(values: Array<string | undefined | null>): string[] {
  const seen = new Set<string>();
  const texts: string[] = [];
  for (const value of values) {
    const text = (value || "").trim();
    if (!text || seen.has(text)) continue;
    seen.add(text);
    texts.push(text);
  }
  return texts;
}

function isGenericQuestion(text: string): boolean {
  return text.startsWith("Which interpretation of");
}

function requestLike(text: string): boolean {
  return text.includes("?") || /^(please|confirm|provide)\b/i.test(text);
}

export function askedQuestion(item: HumanReviewPackage): string {
  const extras = uniqueTexts([
    ...(item.additional_information || []),
    ...(item.remaining_unavailable_information || []),
  ]);
  const packaged = (item.question || item.review_item.recommended_action || "").trim();
  const specific = extras.find((text) => text.includes("?"))
    || extras.find((text) => requestLike(text));
  if (specific) return specific;
  if (isGenericQuestion(packaged) && extras[0]) return extras[0];
  return packaged || item.review_item.title;
}

export function remainingInformation(item: HumanReviewPackage, question: string): string[] {
  return uniqueTexts([
    ...(item.additional_information || []),
    ...(item.remaining_unavailable_information || []),
  ]).filter((text) => text !== question);
}

export function issueLabel(issueType: string): string {
  return issueType.replaceAll("_", " ").toLowerCase().replace(/^\w/, (letter) => letter.toUpperCase());
}
