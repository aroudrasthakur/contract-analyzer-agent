import { describe, expect, it } from "vitest";
import { quotesForPage, spanIndexesForQuote } from "./pdfHighlight";

describe("pdf highlight matching", () => {
  it("marks every span that overlaps a cited quote", () => {
    expect(
      spanIndexesForQuote(
        ["Customer shall pay ", "undisputed invoices within 30 calendar days", " of receipt."],
        "pay undisputed invoices within 30 calendar days",
      ),
    ).toEqual([0, 1]);
  });

  it("matches quotes even when PDF spans omit spaces", () => {
    expect(
      spanIndexesForQuote(["Payment", "is", "due", "upon", "acceptance."], "Payment is due upon acceptance."),
    ).toEqual([0, 1, 2, 3, 4]);
  });

  it("returns only quotes for the visible page", () => {
    expect(
      quotesForPage(
        [
          { page_number: 1, exact_quote: "First page quote." },
          { page_number: 2, exact_quote: "Second page quote." },
          { page_number: 1, exact_quote: "First page quote." },
        ],
        1,
      ),
    ).toEqual(["First page quote."]);
  });
});
