import { useState } from "react";
import type { ExperimentStatus, StatusEvent } from "../types";

type Observation = Pick<StatusEvent, "status" | "progress">;

export interface RunObservation {
  status: ExperimentStatus;
  progress: number;
  conflict: boolean;
  startRequested: boolean;
}

const EMPTY: RunObservation = { status: "pending", progress: 0, conflict: false, startRequested: false };
const terminal = (status: ExperimentStatus) => status === "completed" || status === "failed";

/** Merge evidence, not arrival order. Terminal conflicts need review, not a restart. */
export function mergeRunObservation(previous: RunObservation, incoming?: Observation | null): RunObservation {
  if (!incoming || !["pending", "running", "completed", "failed"].includes(incoming.status)
      || !Number.isFinite(incoming.progress) || incoming.progress < 0 || incoming.progress > 1) return previous;
  const conflict = previous.conflict || (terminal(previous.status) && terminal(incoming.status)
    && previous.status !== incoming.status);
  const status = terminal(previous.status) || (previous.status === "running" && incoming.status === "pending")
    ? previous.status : incoming.status;
  const progress = Math.max(previous.progress, incoming.progress);
  if (status === previous.status && progress === previous.progress && conflict === previous.conflict) return previous;
  return { ...previous, status, progress, conflict };
}

/** Keep evidence per experiment while the register changes selection. No automatic resubmission. */
export function useRunMonitor(id: string | null, poll?: Observation, event?: Observation | null) {
  const [byId, setById] = useState<Record<string, RunObservation>>({});
  const previous = id ? byId[id] ?? EMPTY : EMPTY;
  const current = mergeRunObservation(mergeRunObservation(previous, poll), event);
  // React's conditional render-time adjustment avoids displaying stale pending for one frame.
  if (id && current !== previous) setById({ ...byId, [id]: current });
  function markStartRequested() {
    if (!id) return;
    setById((all) => ({ ...all, [id]: { ...(all[id] ?? EMPTY), startRequested: true } }));
  }
  function clearRejectedStart() {
    if (!id) return;
    setById((all) => {
      const known = all[id];
      return known?.status === "pending" ? { ...all, [id]: { ...known, startRequested: false } } : all;
    });
  }
  return { current, markStartRequested, clearRejectedStart };
}
