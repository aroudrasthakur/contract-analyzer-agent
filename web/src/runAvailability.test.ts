import { describe, expect, it } from "vitest";
import { canCancelRun, canDeleteRun } from "./runAvailability";

describe("run action availability", () => {
  it("cancels unfinished runs and deletes ended runs", () => {
    expect(canCancelRun("IN_PROGRESS")).toBe(true);
    expect(canCancelRun("AWAITING_HUMAN")).toBe(true);
    expect(canCancelRun("COMPLETE")).toBe(false);
    expect(canDeleteRun("COMPLETE")).toBe(true);
    expect(canDeleteRun("INCOMPLETE")).toBe(true);
    expect(canDeleteRun("FAILED")).toBe(true);
    expect(canDeleteRun("IN_PROGRESS")).toBe(false);
    expect(canDeleteRun("AWAITING_HUMAN")).toBe(false);
  });
});
