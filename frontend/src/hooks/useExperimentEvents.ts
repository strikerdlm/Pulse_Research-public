import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { StatusEvent } from "../types";

interface StreamState {
  id: string | null;
  event: StatusEvent | null;
  disconnected: boolean;
}

/** The stream carries observations; the run monitor retains evidence across disconnection. */
export function useExperimentEvents(id: string | null, enabled = true): StreamState {
  const [latest, setLatest] = useState<StreamState>({ id, event: null, disconnected: false });
  const current = latest.id === id ? latest : { id, event: null, disconnected: false };
  if (current !== latest) setLatest(current);

  useEffect(() => {
    if (!id || !enabled || typeof EventSource === "undefined") return;
    const source = new EventSource(api.experiments.eventsUrl(id));
    let closed = false;
    function close() {
      if (closed) return;
      closed = true;
      source.removeEventListener("status", onStatus);
      source.onerror = null;
      source.close();
    }
    function onStatus(message: Event) {
      if (closed || !id) return;
      let event: StatusEvent;
      try {
        event = JSON.parse((message as MessageEvent).data);
      } catch { return; }
      if (!event || !["pending", "running", "completed", "failed"].includes(event.status)
        || !Number.isFinite(event.progress) || event.progress < 0 || event.progress > 1) return;
      setLatest((previous) => {
        const prior = previous.id === id ? previous.event : null;
        // Several SSE callbacks may be batched before React renders. Retain their high-water mark.
        const status = prior?.status === "running" && event.status === "pending" ? prior.status : event.status;
        return { id, event: { ...event, status, progress: Math.max(prior?.progress ?? 0, event.progress) }, disconnected: false };
      });
      if (event.status === "completed" || event.status === "failed") close();
    }
    source.addEventListener("status", onStatus);
    source.onerror = () => {
      if (closed) return;
      setLatest((previous) => ({ id, event: previous.id === id ? previous.event : null, disconnected: true }));
      close();
    };
    return close;
  }, [id, enabled]);
  return current;
}
