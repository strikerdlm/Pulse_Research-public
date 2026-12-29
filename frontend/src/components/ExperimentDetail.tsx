import {
  useExperiment,
  useExperimentData,
  useRunExperiment,
} from "../hooks/useExperiments";
import { useExperimentEvents } from "../hooks/useExperimentEvents";
import { useRunMonitor } from "../hooks/useRunMonitor";
import { ApiError } from "../api/client";
import { formatCreatedAt } from "../formatCreatedAt";
import { DesignSpacePlot } from "./DesignSpacePlot";
import { HairlineRule } from "./HairlineRule";
import { ShapBarPanel } from "./ShapBarPanel";
import { SobolTornadoPanel } from "./SobolTornadoPanel";
import { ProgressMeter } from "./ProgressMeter";
import { RunnerBadge } from "./RunnerBadge";
import { StatusPill } from "./StatusPill";

interface Props {
  experimentId: string | null;
}

export function ExperimentDetail({ experimentId }: Props) {
  const detail = useExperiment(experimentId);
  const data = useExperimentData(experimentId);
  const snapshot = detail.data?.id === experimentId ? detail.data : undefined;
  const settled = snapshot?.status === "completed" || snapshot?.status === "failed";
  const stream = useExperimentEvents(experimentId, !settled);
  const { current, markStartRequested, clearRejectedStart } = useRunMonitor(experimentId, snapshot, stream.event);
  const run = useRunExperiment();
  const ownMutation = run.variables === experimentId;

  if (!experimentId) {
    return (
      <div className="border border-rule bg-panel p-12 text-center">
        <p className="font-display italic text-2xl text-ink-faded">
          no run selected.
        </p>
        <p className="mt-2 font-mono text-[11px] uppercase tracking-[0.2em] text-ink-quiet">
          select a row above to inspect.
        </p>
      </div>
    );
  }

  if (detail.isError && !snapshot) {
    return (
      <p role="alert" className="border border-rule p-6 text-warn">
        Could not load the selected experiment.{" "}
        <button type="button" className="underline" disabled={detail.isFetching}
          onClick={() => void detail.refetch()}>Retry</button>
      </p>
    );
  }

  if (detail.isLoading || !snapshot) {
    return (
      <div className="border border-rule bg-panel p-12">
        <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-ink-faded">
          retrieving…
        </p>
      </div>
    );
  }

  const exp = snapshot;
  const liveStatus = current.status;
  const liveProgress = current.progress;
  const canRun = liveStatus === "pending" && !current.startRequested && !current.conflict && !detail.isError;

  const variant =
    liveStatus === "completed"
      ? "done"
      : liveStatus === "failed"
        ? "fail"
        : liveStatus === "running"
          ? "running"
          : "idle";

  return (
    <article className="border border-rule bg-panel">
      {detail.isError && (
        <p role="alert" className="px-6 pt-4 text-warn">
          Refresh failed. Showing the last known state.{" "}
          <button type="button" className="underline" disabled={detail.isFetching}
            onClick={() => void detail.refetch()}>Retry</button>
        </p>
      )}
      {current.conflict && <p role="alert" className="px-6 pt-4 text-warn">Conflicting terminal statuses. Verify the experiment on the server; no restart is permitted.</p>}
      {stream.disconnected && !settled && <p role="status" className="px-6 pt-4 text-ink-faded">Live stream disconnected. Retaining observed progress while polling the server.</p>}
      {current.startRequested && liveStatus === "pending" && <p role="status" className="px-6 pt-4 text-ink-faded">Start requested. Waiting for server confirmation; this request will not be resubmitted automatically.</p>}
      <header className="px-6 py-4 flex flex-wrap gap-3 items-baseline justify-between border-b border-rule [overflow-wrap:anywhere]">
        <div>
          <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-ink-faded">
            exp / {exp.id.slice(0, 8)}
          </p>
          <h2
            className="font-display font-light text-2xl text-ink mt-1"
            style={{ fontVariationSettings: '"opsz" 72, "SOFT" 30' }}
          >
            {exp.name}
          </h2>
        </div>
        <div className="flex flex-col items-end gap-2">
          <StatusPill status={liveStatus} />
          <div className="flex items-center gap-2">
            {exp.engine_label && <RunnerBadge kind={exp.engine_label} />}
            {exp.failed_rows > 0 && (
              <span
                data-testid="failed-rows-chip"
                className="inline-flex items-center gap-1.5 border border-warn/40 text-warn px-2 py-[2px] font-mono text-[10px] tracking-[0.18em]"
              >
                <span aria-hidden="true">!</span>
                {exp.failed_rows} FAILED
              </span>
            )}
          </div>
        </div>
      </header>

      <div className="px-6 py-5 grid grid-cols-2 sm:grid-cols-4 gap-4">
        <Field label="n_base" value={exp.n_base.toString()} />
        <Field label="design rows" value={exp.n_design_rows.toString()} />
        <Field label="seed" value={exp.seed.toString()} />
        <Field
          label="created"
          value={formatCreatedAt(exp.created_at)}
          small
        />
      </div>

      <div className="px-6 pb-4">
        <ProgressMeter value={liveProgress} label="TELEMETRY" variant={variant} />
      </div>

      <div className="px-6 pb-6">
        <button
          type="button"
          disabled={!canRun || (ownMutation && run.isPending)}
          onClick={() => {
            if (!canRun) return;
            markStartRequested();
            run.mutate(exp.id, {
              onError: async (error) => {
                // Only this explicit server rollback response permits a manual retry of the same ID.
                if (error instanceof ApiError && error.status === 503 && error.detail === "could not schedule experiment") {
                  const refreshed = await detail.refetch();
                  if (refreshed.isSuccess && refreshed.data?.id === exp.id && refreshed.data.status === "pending") clearRejectedStart();
                }
              },
            });
          }}
          className={`border px-4 py-2 font-mono text-[11px] uppercase tracking-[0.2em] transition-colors ${
            canRun
              ? "border-signal/60 text-signal hover:bg-signal/10"
              : "border-rule text-ink-quiet cursor-not-allowed"
          }`}
        >
          {detail.isError ? "Waiting for refresh" : (ownMutation && run.isPending) ? "Starting…" : current.startRequested && liveStatus === "pending" ? "Awaiting confirmation" : canRun ? "▸ commence run" : `cannot run · ${liveStatus}`}
        </button>
        {ownMutation && run.isError && (
          <p className="mt-2 font-mono text-[10px] text-warn">
            {(run.error as Error).message}
          </p>
        )}
      </div>

      <HairlineRule label="design envelope" />
      <div className="p-6 pt-0">
        {data.data ? (
          <DesignSpacePlot
            rows={data.data.rows}
            outputs={data.data.outputs}
            axes={data.data.axes}
            outputRange={data.data.output_range}
            subtitle={`${data.data.n_returned} / ${data.data.n_design_rows} rows · seed ${exp.seed}`}
          />
        ) : data.isError ? (
          <p role="alert" className="text-warn">
            Could not load the design.{" "}
            <button type="button" className="underline" disabled={data.isFetching}
              onClick={() => void data.refetch()}>Retry</button>
          </p>
        ) : (
          <div className="bg-panel border border-rule p-12 text-center" role="status">
            <p className="font-mono text-[10px] uppercase tracking-[0.2em] text-ink-faded">
              loading design…
            </p>
          </div>
        )}
      </div>
      <SobolTornadoPanel
        experimentId={exp.id}
        status={exp.status}
        hasOutputs={exp.has_outputs}
      />
      <ShapBarPanel
        experimentId={exp.id}
        status={exp.status}
        hasOutputs={exp.has_outputs}
      />
    </article>
  );
}

function Field({
  label,
  value,
  small,
}: {
  label: string;
  value: string;
  small?: boolean;
}) {
  return (
    <div className="flex flex-col gap-1 border-l border-rule pl-3">
      <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-ink-faded">
        {label}
      </span>
      <span
        className={`font-mono text-ink tabular-nums ${
          small ? "text-[11px]" : "text-[16px]"
        }`}
      >
        {value}
      </span>
    </div>
  );
}
