export function formatBytes(size: number): string {
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatWhen(value: string | null | undefined): string {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function formatNumber(value: unknown): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "Unavailable";
  return new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 }).format(value);
}

export function statusLabel(status: string | null | undefined): string {
  switch (status) {
    case "IN_PROGRESS":
      return "In progress";
    case "AWAITING_HUMAN":
      return "Review required";
    case "COMPLETE":
      return "Complete";
    case "INCOMPLETE":
      return "Incomplete";
    case "FAILED":
      return "Failed";
    case "COMPLETE_WITH_UNRESOLVED_ISSUES":
      return "Complete with unresolved issues";
    case "PARTIAL":
      return "Partial";
    default:
      return status || "Unknown";
  }
}

export function phaseLabel(phase: string | null | undefined): string {
  switch (phase) {
    case "parse_document":
      return "Reading document";
    case "initialize_review":
      return "Preparing review";
    case "review_agent":
      return "Reviewing contract";
    case "execute_tools":
      return "Running calculations or inspecting evidence";
    case "validate_review":
      return "Validating findings";
    case "prepare_human_review":
    case "human_review_interrupt":
      return "Awaiting human review";
    case "record_human_decisions":
      return "Recording human decisions";
    case "generate_report":
      return "Generating report";
    default:
      return phase ? phase.replaceAll("_", " ") : "Starting analysis";
  }
}

export function categoryLabel(category: string | undefined): string {
  if (!category) return "Review";
  return category.charAt(0).toUpperCase() + category.slice(1);
}

export function humanizeToken(value: string | null | undefined): string {
  if (!value) return "Not recorded";
  return value
    .replaceAll("_", " ")
    .toLowerCase()
    .replace(/^\w/, (letter) => letter.toUpperCase());
}

export function humanizeReportText(value: string | null | undefined): string {
  if (!value) return "";
  return value
    .replace(/\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b/g, (token) => humanizeToken(token))
    .replace(/\b(CRITICAL|HIGH|MEDIUM|LOW|NONE)\b/g, (token) => humanizeToken(token));
}

export function severityClass(severity: string | null | undefined): string {
  return `sev-box-${severity || "NONE"}`;
}

export function asRecord<T>(value: Record<string, T> | T[] | undefined): Record<string, T> {
  if (!value) return {};
  if (Array.isArray(value)) {
    const mapped: Record<string, T> = {};
    for (const item of value) {
      const key = (item as { rule_id?: string }).rule_id;
      if (key) mapped[key] = item;
    }
    return mapped;
  }
  return value;
}

/** During a resumed analysis, the live run status takes precedence over an older report. */
export function displayStatus(
  runStatus: string | null | undefined,
  reportStatus: string | null | undefined,
): string | null | undefined {
  if (runStatus === "IN_PROGRESS" || runStatus === "AWAITING_HUMAN" || runStatus === "FAILED" || runStatus === "INCOMPLETE") {
    return runStatus;
  }
  if (reportStatus === "PARTIAL") {
    return "INCOMPLETE";
  }
  return reportStatus || runStatus;
}

export function citationValidity(finding: { evidence?: Array<{ citation_match?: string }>; related_evidence?: Array<{ citation_match?: string }>; conflicting_evidence?: Array<{ citation_match?: string }> }): string {
  const matches = [
    ...(finding.evidence || []),
    ...(finding.related_evidence || []),
    ...(finding.conflicting_evidence || []),
  ].map((item) => item.citation_match || "UNCHECKED");
  if (!matches.length) return "UNCHECKED";
  if (matches.some((item) => item === "NOT_FOUND")) return "NOT_FOUND";
  if (matches.every((item) => item === "EXACT")) return "EXACT";
  return "UNCHECKED";
}

export function statusTone(status: string | null | undefined): "success" | "attention" | "error" | "neutral" {
  if (status === "COMPLETE") return "success";
  if (status === "FAILED") return "error";
  if (["AWAITING_HUMAN", "COMPLETE_WITH_UNRESOLVED_ISSUES", "PARTIAL", "INCOMPLETE"].includes(status || "")) {
    return "attention";
  }
  return "neutral";
}
