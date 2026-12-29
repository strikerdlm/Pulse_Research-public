import { useEffect, useState } from "react";

import { api } from "../api/client";
import type { StatusEvent } from "../types";

/**
 * Open an EventSource to the experiment's SSE stream and surface the latest
 * status event. Cleans up on unmount or when `id` changes; closes on terminal
 * status so the browser does not retry indefinitely.
 */
export function useExperimentEvents(id: string | null): StatusEvent | null {
  const [latest, setLatest] = useState<{ id: string; event: StatusEvent } | null>(null);

  useEffect(() => {
    if (!id || typeof EventSource === "undefined") return;

    const source = new EventSource(api.experiments.eventsUrl(id));
    function close() {
      source.removeEventListener("status", onStatus);
      source.onerror = null;
      source.close();
    }

    function onStatus(message: Event) {
      if (!id) return;
      let event: StatusEvent;
      try {
        event = JSON.parse((message as MessageEvent).data);
      } catch {
        return;
      }
      if (!event || !["pending", "running", "completed", "failed"].includes(event.status)
        || !Number.isFinite(event.progress) || event.progress < 0 || event.progress > 1) return;

      setLatest({ id, event });
      if (event.status === "completed" || event.status === "failed") close();
    }

    source.addEventListener("status", onStatus);
    source.onerror = () => {
      // The detail query continues polling after a disconnect.
      setLatest(null);
      close();
    };
    return close;
  }, [id]);

  return latest?.id === id ? latest.event : null;
}
