import { act, fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import type { ExperimentDetail as Detail, StatusEvent } from "../types";
import { ExperimentDetail } from "../components/ExperimentDetail";
import { ApiError } from "../api/client";

const state = vi.hoisted(() => ({
  detail: null as Detail | null,
  event: null as StatusEvent | null,
  disconnected: false,
  mutate: vi.fn(),
  refetch: vi.fn(),
}));
vi.mock("../hooks/useExperiments", () => ({
  useExperiment: () => ({ data: state.detail, isError: false, isLoading: false, refetch: state.refetch }),
  useExperimentData: () => ({}),
  useRunExperiment: () => ({ mutate: state.mutate, isPending: false, isError: false }),
}));
vi.mock("../hooks/useExperimentEvents", () => ({
  useExperimentEvents: () => ({ event: state.event, disconnected: state.disconnected }),
}));
vi.mock("../components/SobolTornadoPanel", () => ({ SobolTornadoPanel: () => null }));
vi.mock("../components/ShapBarPanel", () => ({ ShapBarPanel: () => null }));
function detail(id: string, status: Detail["status"] = "pending", progress = 0): Detail {
  return { id, name: "Synthetic", n_base: 4, seed: 1, status, progress, n_design_rows: 96,
    created_at: "2026-01-01T00:00:00Z", error: null, has_outputs: false, engine_label: "", failed_rows: 0 };
}
beforeEach(() => {
  state.detail = detail("a"); state.event = null; state.disconnected = false; state.mutate.mockClear(); state.refetch.mockReset();
});
it("never re-enables commence or lowers the shown progress after stream loss", () => {
  const { rerender } = render(<ExperimentDetail experimentId="a" />);
  expect(screen.getByRole("button", { name: /commence run/i })).toBeEnabled();
  state.event = { status: "running", progress: 0.8 };
  rerender(<ExperimentDetail experimentId="a" />);
  expect(screen.getByTestId("progress-meter")).toHaveTextContent("80%");
  state.event = null; state.disconnected = true;
  rerender(<ExperimentDetail experimentId="a" />);
  expect(screen.getByTestId("progress-meter")).toHaveTextContent("80%");
  expect(screen.getByRole("button", { name: /cannot run/i })).toBeDisabled();
  state.detail = detail("a", "running", 0.2); state.event = { status: "running", progress: 0.3 };
  rerender(<ExperimentDetail experimentId="a" />);
  expect(screen.getByTestId("progress-meter")).toHaveTextContent("80%");
});
it("latches start before acknowledgement and remembers it when switching A-B-A", () => {
  const { rerender } = render(<ExperimentDetail experimentId="a" />);
  fireEvent.click(screen.getByRole("button", { name: /commence run/i }));
  expect(state.mutate).toHaveBeenCalledTimes(1);
  expect(screen.getByRole("button", { name: /awaiting confirmation/i })).toBeDisabled();
  state.detail = detail("b"); rerender(<ExperimentDetail experimentId="b" />);
  expect(screen.getByRole("button", { name: /commence run/i })).toBeEnabled();
  state.detail = detail("a"); rerender(<ExperimentDetail experimentId="a" />);
  expect(screen.getByRole("button", { name: /awaiting confirmation/i })).toBeDisabled();
  expect(state.mutate).toHaveBeenCalledTimes(1);
});


it("only enables a manually retried start after explicit rollback and a fresh pending poll", async () => {
  render(<ExperimentDetail experimentId="a" />);
  fireEvent.click(screen.getByRole("button", { name: /commence run/i }));
  const onError = state.mutate.mock.calls[0][1].onError;
  await act(() => onError(new Error("network timeout")));
  expect(state.refetch).not.toHaveBeenCalled();
  expect(screen.getByRole("button", { name: /awaiting confirmation/i })).toBeDisabled();
  state.refetch.mockResolvedValueOnce({ isSuccess: true, data: detail("b") });
  await act(() => onError(new ApiError(503, "could not schedule experiment", "not admitted")));
  expect(screen.getByRole("button", { name: /awaiting confirmation/i })).toBeDisabled();
  state.refetch.mockResolvedValue({ isSuccess: true, data: detail("a") });
  await act(() => onError(new ApiError(503, "could not schedule experiment", "not admitted")));
  expect(state.refetch).toHaveBeenCalledTimes(2);
  expect(screen.getByRole("button", { name: /commence run/i })).toBeEnabled();
  expect(state.mutate).toHaveBeenCalledTimes(1);
});
