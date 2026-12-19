import { statusLabel, statusTone } from "./format";

export default function StatusLabel({ status }: { status: string | null | undefined }) {
  return (
    <span className={`status-indicator tone-${statusTone(status)}`}>
      <span className="status-dot" aria-hidden="true" />
      {statusLabel(status)}
    </span>
  );
}
