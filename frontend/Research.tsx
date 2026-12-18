import { useState, useEffect } from "react";

export type Model = {
  version: string;
  ready: boolean;
  presets: string[];
  reason?: string;
  architecture?: string;
  checkpoint_id?: string;
  state?: string;
  preset?: string;
  parameters?: number;
  weight_bytes?: number;
  training?: {
    run_id: string;
    steps: number;
    stop_reason: string;
    history: { step: number; train_loss: number; validation_loss: number }[];
  };
};
type Row = {
  trial_id: string;
  image_id: string;
  method_id: string;
  editor_id: string;
  condition_id: string;
  checkpoint_id: string | null;
  status: string;
  outcome: string;
  editor_seconds: number | null;
  reason: string | null;
};
type Score = {
  eligible?: number;
  psr?: number | null;
  planned: number;
  scoreable: number;
};
type Report = {
  run_id: string;
  config: string;
  blockers?: Record<string, string>;
  records: Row[];
  editors: Record<
    string,
    {
      performance?: Record<
        string,
        {
          mean_generation_seconds: number | null;
          peak_allocated_mib: number | null;
        }
      >;
      by_condition: Record<string, Record<string, Score>>;
    }
  >;
};

async function read(url: string, options?: RequestInit) {
  const response = await fetch("/api/" + url, options);
  if (!response.ok)
    throw Error(
      "Run unavailable. Check the local records or retry after the worker finishes.",
    );
  return response.json();
}

export function Research({ model }: { model?: Model }) {
  const [runs, setRuns] = useState<string[]>([]);
  const [run, setRun] = useState("");
  const [report, setReport] = useState<Report>();
  const [message, setMessage] = useState("");
  const [job, setJob] = useState("");
  const [filters, setFilters] = useState<Record<string, string>>({});
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (!open) return;
    let live = true;
    read("reports")
      .then((ids) => {
        if (live) setRuns(ids);
      })
      .catch((e) => {
        if (live) setMessage(e.message);
      });
    return () => {
      live = false;
    };
  }, [open, job]);
  useEffect(() => {
    if (!run) return;
    let live = true;
    read("reports/" + run)
      .then((data) => {
        if (live) setReport(data);
      })
      .catch((e) => {
        if (live) setMessage(e.message);
      });
    return () => {
      live = false;
    };
  }, [run, job, open]);
  useEffect(() => {
    if (!job) return;
    let live = true;
    let timer: number;
    async function poll() {
      try {
        const data = await read("jobs/" + job);
        if (!live) return;
        if (data.state === "failed") {
          setMessage(
            (data.error?.code ?? "FAILED") +
              " · Check CUDA, model cache and synthetic baseline setup.",
          );
          setJob("");
          return;
        }
        if (data.state === "succeeded") {
          setReport(undefined);
          setRun(data.result.run_id);
          setMessage("Pilot complete");
          setJob("");
          return;
        }
        setMessage("Pilot · " + data.stage);
        timer = window.setTimeout(poll, 2000);
      } catch (e) {
        if (live) {
          setMessage("Job status unavailable");
          setJob("");
        }
      }
    }
    poll();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [job]);

  const keys = [
    "method_id",
    "editor_id",
    "condition_id",
    "checkpoint_id",
  ] as const;
  const rows =
    report?.records.filter((row) =>
      keys.every((key) => !filters[key] || row[key] === filters[key]),
    ) ?? [];
  return (
    <details
      className="research"
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
      <summary>Model information &amp; Evaluation Lab</summary>
      <h2>CloakGuardNet</h2>
      <p>{model?.ready ? "Ready" : (model?.reason ?? "Status unavailable")}</p>
      {model?.checkpoint_id && (
        <p>
          {model.architecture} · {model.checkpoint_id} · {model.state} ·{" "}
          {model.preset} · {model.parameters ?? "N/A"} parameters ·{" "}
          {model.weight_bytes ?? "N/A"} bytes
        </p>
      )}
      {model?.training && (
        <details>
          <summary>
            Training history · {model.training.run_id} · {model.training.steps}{" "}
            steps · {model.training.stop_reason}
          </summary>
          <table>
            <thead>
              <tr>
                <th>Step</th>
                <th>Training loss</th>
                <th>Validation loss</th>
              </tr>
            </thead>
            <tbody>
              {model.training.history.map((point) => (
                <tr key={point.step}>
                  <td>{point.step}</td>
                  <td>{point.train_loss}</td>
                  <td>{point.validation_loss}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
      <h2>Evaluation reports</h2>
      <p>
        Four synthetic scenes · 24 primary editor trials. Running the pilot uses
        the local GPU and queues other jobs. Viewing outputs reveals method
        labels. Finish blind review first.
      </p>
      <button
        disabled={!!job}
        onClick={async () => {
          try {
            const task = await read("jobs/evaluate", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ manifest: "p3-shapes-v1" }),
            });
            setJob(task.job_id);
          } catch (e) {
            setMessage("Could not queue pilot. Check worker availability.");
          }
        }}
      >
        Run synthetic pilot
      </button>
      {message && <p role="status">{message}</p>}
      {open &&
        (runs.length ? (
          <p>
            <label>
              Run / configuration{" "}
              <select
                value={run}
                onChange={(e) => {
                  setRun(e.target.value);
                  setFilters({});
                  setReport(undefined);
                  setMessage("");
                }}
              >
                <option value="">Choose a report</option>
                {runs.map((id) => (
                  <option key={id}>{id}</option>
                ))}
              </select>
            </label>
          </p>
        ) : (
          <p>No local reports available.</p>
        ))}
      {report && (
        <>
          <p>Configuration · {report.config}</p>
          <div className="actions">
            {keys.map((key) => (
              <label key={key}>
                {key.replace("_id", "")}{" "}
                <select
                  aria-label={key.replace("_id", "")}
                  value={filters[key] ?? ""}
                  onChange={(e) =>
                    setFilters({ ...filters, [key]: e.target.value })
                  }
                >
                  <option value="">All</option>
                  {[...new Set(report.records.map((r) => r[key]))].map(
                    (x) => x && <option key={x}>{x}</option>,
                  )}
                </select>
              </label>
            ))}
          </div>
          <p>
            {rows.length} planned ·{" "}
            {rows.filter((r) => r.status === "generated").length} generated ·{" "}
            {rows.filter((r) => r.outcome !== "unknown").length} scored
          </p>
          {Object.entries(report.blockers ?? {}).map(([name, reason]) => (
            <p key={name}>
              {name} unavailable. {reason}
            </p>
          ))}
          {[
            ...new Set(
              rows.map(
                (r) => r.editor_id + "/" + r.condition_id + "/" + r.method_id,
              ),
            ),
          ].map((key) => {
            const [editor, condition, method] = key.split("/");
            const perf = report.editors[editor].performance?.[method];
            const score =
              report.editors[editor].by_condition[condition][method];
            return (
              <p key={key}>
                {key} · {score.scoreable}/{score.planned} scored{" "}
                {method !== "C1" &&
                  " · Eligible " +
                    score.eligible +
                    " · PSR " +
                    (score.psr == null
                      ? "N/A"
                      : (100 * score.psr).toFixed(1) + "%")}
                {perf && (
                  <small>
                    {" "}
                    Generation{" "}
                    {perf.mean_generation_seconds == null
                      ? "N/A"
                      : perf.mean_generation_seconds.toFixed(3) + " s"}{" "}
                    / Peak allocated{" "}
                    {perf.peak_allocated_mib == null
                      ? "N/A"
                      : perf.peak_allocated_mib.toFixed(1) + " MiB"}
                  </small>
                )}
              </p>
            );
          })}
          <div className="actions">
            {["csv", "json"].map((f) => (
              <a
                key={f}
                href={"/api/reports/" + report.run_id + "/export?format=" + f}
                download={report.run_id + "." + f}
              >
                Full {f.toUpperCase()}
              </a>
            ))}
          </div>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Trial</th>
                  <th>Result</th>
                  <th>Editor time</th>
                  <th>Outcome</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.trial_id}>
                    <td>
                      {row.image_id} {row.condition_id} {row.method_id}
                    </td>
                    <td>
                      {row.status === "generated" ? (
                        <a
                          target="_blank"
                          rel="noreferrer"
                          href={
                            "/api/reports/" +
                            report.run_id +
                            "/output/" +
                            row.trial_id
                          }
                        >
                          View output
                        </a>
                      ) : (
                        (row.reason ?? row.status)
                      )}
                    </td>
                    <td>
                      {row.editor_seconds == null
                        ? "N/A"
                        : row.editor_seconds.toFixed(2) + " s"}
                    </td>
                    <td>{row.outcome}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </details>
  );
}
