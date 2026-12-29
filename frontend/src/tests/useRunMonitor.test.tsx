import { act, renderHook } from "@testing-library/react";
import { expect, it } from "vitest";
import { useRunMonitor } from "../hooks/useRunMonitor";
import type { StatusEvent } from "../types";

const pending: StatusEvent = { status: "pending", progress: 0 };
const running = (progress: number): StatusEvent => ({ status: "running", progress });
const props = (id: string, poll: StatusEvent = pending, event: StatusEvent | null = null) => ({ id, poll, event });
const mount = () => renderHook(({ id, poll, event }) => useRunMonitor(id, poll, event), { initialProps: props("a") });

it("retains observed progress over stale polls, reversed events and a disconnected stream", () => {
  const { result, rerender } = mount();
  rerender(props("a", pending, running(0.8)));
  rerender(props("a", pending));
  expect(result.current.current).toMatchObject(running(0.8));
  rerender(props("a", running(0.2), running(0.3)));
  expect(result.current.current).toMatchObject(running(0.8));
});

it("keeps terminal states closed and marks contradictory terminal evidence", () => {
  const { result, rerender } = mount();
  rerender(props("a", running(0.7), { status: "completed", progress: 1 }));
  rerender(props("a", running(0.1), pending));
  expect(result.current.current).toMatchObject({ status: "completed", progress: 1, conflict: false });
  rerender(props("a", { status: "failed", progress: 0.6 }));
  expect(result.current.current).toMatchObject({ status: "completed", progress: 1, conflict: true });
});

it("remembers each ID across A-B-A and accepts a fresh distinct run", () => {
  const { result, rerender } = mount();
  rerender(props("a", pending, running(0.8)));
  rerender(props("b"));
  expect(result.current.current).toMatchObject(pending);
  act(() => result.current.markStartRequested());
  rerender(props("a"));
  expect(result.current.current).toMatchObject({ status: "running", progress: 0.8, startRequested: false });
  rerender(props("b"));
  expect(result.current.current).toMatchObject({ ...pending, startRequested: true });
  act(() => result.current.clearRejectedStart());
  expect(result.current.current.startRequested).toBe(false);
});

it("does not clear an admitted start or accept invalid progress", () => {
  const { result, rerender } = mount();
  act(() => result.current.markStartRequested());
  rerender(props("a", running(0.4), running(Number.NaN)));
  act(() => result.current.clearRejectedStart());
  expect(result.current.current).toMatchObject({ status: "running", progress: 0.4, startRequested: true });
});
