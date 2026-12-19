import { describe, expect, it } from "vitest";
import { formatBytes, phaseLabel, statusLabel } from "./format";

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
