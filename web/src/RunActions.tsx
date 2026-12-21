import { useState } from "react";
import { cancelAnalysis, deleteAnalysis } from "./api";
import { canCancelRun, canDeleteRun } from "./runAvailability";

export default function RunActions({
  analysisId,
  status,
  compact = false,
  onCancelled,
  onDeleted,
}: {
  analysisId: string;
  status: string | null | undefined;
  compact?: boolean;
  onCancelled?: () => void;
  onDeleted?: () => void;
}) {
  const [busy, setBusy] = useState<"cancel" | "delete" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const showCancel = canCancelRun(status);
  const showDelete = canDeleteRun(status);
  if (!showCancel && !showDelete) return null;

  const cancel = async () => {
    if (busy) return;
    if (!window.confirm("Cancel this analysis? The run will stop and be marked incomplete.")) return;
    setBusy("cancel");
    setError(null);
    try {
      await cancelAnalysis(analysisId);
      onCancelled?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "The analysis could not be cancelled.");
    } finally {
      setBusy(null);
    }
  };

  const remove = async () => {
    if (busy) return;
    if (!window.confirm("Delete this analysis? This removes the saved review and uploaded files.")) return;
    setBusy("delete");
    setError(null);
    try {
      await deleteAnalysis(analysisId);
      onDeleted?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "The analysis could not be deleted.");
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className={`run-actions ${compact ? "compact" : ""}`}>
      {showCancel ? (
        <button type="button" className="btn" disabled={busy !== null} onClick={() => void cancel()}>
          {busy === "cancel" ? "Cancelling…" : "Cancel run"}
        </button>
      ) : null}
      {showDelete ? (
        <button type="button" className="btn danger" disabled={busy !== null} onClick={() => void remove()}>
          {busy === "delete" ? "Deleting…" : "Delete run"}
        </button>
      ) : null}
      {error ? <p className="error run-actions-error" role="alert">{error}</p> : null}
    </div>
  );
}
