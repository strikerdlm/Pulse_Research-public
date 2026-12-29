import { act, renderHook } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { useExperimentEvents } from "../hooks/useExperimentEvents";

const streams: Stream[] = [];

class Stream extends EventTarget {
  close = vi.fn();
  onerror: (() => void) | null = null;
  constructor() { super(); streams.push(this); }
  send(status: string, progress: number) {
    this.dispatchEvent(new MessageEvent("status", { data: JSON.stringify({ status, progress }) }));
  }
}

afterEach(() => {
  vi.unstubAllGlobals();
  streams.length = 0;
});

it("isolates run updates and falls back to polling on disconnect", () => {
  vi.stubGlobal("EventSource", Stream);
  const { result, rerender } = renderHook((id: string) => useExperimentEvents(id), { initialProps: "a" });
  act(() => streams[0].send("running", 0.2));
  expect(result.current?.progress).toBe(0.2);
  rerender("b");
  expect(streams[0].close).toHaveBeenCalled();
  act(() => streams[0].send("completed", 1));
  expect(result.current).toBeNull();
  act(() => streams[1].send("running", 0.3));
  act(() => streams[1].send("unknown", 4));
  expect(result.current?.progress).toBe(0.3);
  act(() => streams[1].onerror?.());
  expect(result.current).toBeNull();
  expect(streams[1].close).toHaveBeenCalled();
});

it("retains the terminal status and ignores late events", () => {
  vi.stubGlobal("EventSource", Stream);
  const { result } = renderHook(() => useExperimentEvents("a"));
  act(() => streams[0].send("completed", 1));
  expect(streams[0].close).toHaveBeenCalled();
  act(() => streams[0].send("running", 0.2));
  expect(result.current?.status).toBe("completed");
});
