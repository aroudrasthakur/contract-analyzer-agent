import { describe, expect, it } from "vitest";
import { displayStatus, formatBytes, phaseLabel, statusLabel, statusTone } from "./format";

describe("format helpers", () => {
  it("formats file sizes", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(2048)).toBe("2.0 KB");
  });

  it("labels backend statuses without inventing progress", () => {
    expect(statusLabel("AWAITING_HUMAN")).toBe("Review required");
    expect(phaseLabel("execute_tools")).toBe("Running calculations or inspecting evidence");
  });
});


describe("analysis status presentation", () => {
  it("prefers a live, incomplete, or failed run over a stale completed report", () => {
    expect(displayStatus("AWAITING_HUMAN", "COMPLETE")).toBe("AWAITING_HUMAN");
    expect(displayStatus("IN_PROGRESS", "COMPLETE")).toBe("IN_PROGRESS");
    expect(displayStatus("FAILED", "COMPLETE")).toBe("FAILED");
    expect(displayStatus("INCOMPLETE", "COMPLETE")).toBe("INCOMPLETE");
    expect(displayStatus("COMPLETE", "PARTIAL")).toBe("INCOMPLETE");
  });

  it("preserves unresolved completion and keeps semantic status colors distinct", () => {
    expect(displayStatus("COMPLETE", "COMPLETE_WITH_UNRESOLVED_ISSUES")).toBe("COMPLETE_WITH_UNRESOLVED_ISSUES");
    expect(statusTone("COMPLETE")).toBe("success");
    expect(statusTone("COMPLETE_WITH_UNRESOLVED_ISSUES")).toBe("attention");
    expect(statusTone("FAILED")).toBe("error");
    expect(statusTone(null)).toBe("neutral");
  });
});
