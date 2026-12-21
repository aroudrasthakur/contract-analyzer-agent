export interface HighlightQuote {
  page_number: number;
  exact_quote: string;
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function flexiblePattern(quote: string): RegExp | null {
  const trimmed = quote.trim();
  if (!trimmed) return null;
  const flexible = escapeRegExp(trimmed).replace(/\s+/g, "\\s+");
  return new RegExp(flexible, "i");
}

function joinedSpans(spanTexts: string[], separator: string): { text: string; ranges: Array<{ start: number; end: number }> } {
  const ranges: Array<{ start: number; end: number }> = [];
  let text = "";
  spanTexts.forEach((span, index) => {
    if (index > 0) text += separator;
    const start = text.length;
    text += span;
    ranges.push({ start, end: text.length });
  });
  return { text, ranges };
}

function overlappingSpans(
  ranges: Array<{ start: number; end: number }>,
  matchStart: number,
  matchEnd: number,
): number[] {
  return ranges
    .map((range, index) => (range.end > matchStart && range.start < matchEnd ? index : -1))
    .filter((index) => index >= 0);
}

function findInJoined(spanTexts: string[], quote: string, separator: string): number[] {
  const pattern = flexiblePattern(quote);
  if (!pattern) return [];
  const joined = joinedSpans(spanTexts, separator);
  const match = pattern.exec(joined.text);
  if (!match || match.index == null) return [];
  return overlappingSpans(joined.ranges, match.index, match.index + match[0].length);
}

export function spanIndexesForQuote(spanTexts: string[], quote: string): number[] {
  const direct = findInJoined(spanTexts, quote, "");
  if (direct.length) return direct;
  const spaced = findInJoined(spanTexts, quote, " ");
  if (spaced.length) return spaced;
  const shortened = quote.trim().slice(0, 48);
  if (shortened && shortened !== quote.trim()) {
    return spanIndexesForQuote(spanTexts, shortened);
  }
  return [];
}

export function quotesForPage(quotes: HighlightQuote[], page: number): string[] {
  const seen = new Set<string>();
  const selected: string[] = [];
  for (const quote of quotes) {
    if (quote.page_number !== page) continue;
    const text = quote.exact_quote.trim();
    if (!text || seen.has(text)) continue;
    seen.add(text);
    selected.push(text);
  }
  return selected;
}

export function highlightTextLayer(spans: ArrayLike<HTMLElement>, quotes: string[]): HTMLElement | null {
  const items = Array.from(spans);
  items.forEach((span) => span.classList.remove("pdf-highlight"));
  if (!quotes.length || !items.length) return null;
  const spanTexts = items.map((span) => span.textContent || "");
  const indexes = new Set<number>();
  for (const quote of quotes) {
    for (const index of spanIndexesForQuote(spanTexts, quote)) {
      indexes.add(index);
    }
  }
  let first: HTMLElement | null = null;
  for (const index of [...indexes].sort((left, right) => left - right)) {
    const span = items[index];
    if (!span) continue;
    span.classList.add("pdf-highlight");
    if (!first) first = span;
  }
  return first;
}
