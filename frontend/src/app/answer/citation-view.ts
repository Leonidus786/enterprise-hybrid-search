import type { Components } from "../../lib/api/contract.generated";

type Citation = Components["AnswerCitation"];
export type QuoteStatus = "not_provided" | "empty" | "exact" | "not_exact";

// Literal containment in the response text only; no claim of entailment,
// authenticity, gold relevance or independently verified document integrity.
export function citationQuoteStatus(citation: Citation): QuoteStatus {
  const quote = citation.quote;
  if (quote === null) return "not_provided";
  if (!quote.trim()) return "empty";
  return citation.text.includes(quote) ? "exact" : "not_exact";
}

export function citationEntries(citations: readonly Citation[]) {
  // Preserve order and every returned reference, including repeated IDs.
  return citations.map((citation, index) => ({
    key: index,
    citation,
    title: citation.title?.trim() || "Untitled document",
    source: citation.source?.trim() || "Source not provided",
    quoteStatus: citationQuoteStatus(citation),
  }));
}
