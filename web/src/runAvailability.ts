export function canCancelRun(status: string | null | undefined): boolean {
  return status === "IN_PROGRESS" || status === "AWAITING_HUMAN";
}

export function canDeleteRun(status: string | null | undefined): boolean {
  return status === "COMPLETE" || status === "INCOMPLETE" || status === "FAILED";
}
