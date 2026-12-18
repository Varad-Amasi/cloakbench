import { useState, useEffect } from "react";
import { DownloadIcon } from "./icons";

export type Model = {
  version: string;
  ready: boolean;
  presets: string[];
  model_revision?: string;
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

const METHOD_NAMES: Record<string, string> = {
  C1: "Clean baseline",
  C2: "Random noise (±4)",
  C3: "Conventional V1",
  C4: "Compression-aware V2",
  C5: "Learned CloakGuardNet",
};

const CONDITION_NAMES: Record<string, string> = {
  T0: "Pristine PNG",
  T1: "JPEG 75",
};

const EDITOR_NAMES: Record<string, string> = {
  primary_editor: "SD 1.5 Inpainting",
  secondary_editor: "SD 2 Inpainting",
};

async function read(url: string, options?: RequestInit) {
  const response = await fetch("/api/" + url, options);
  if (!response.ok)
    throw Error(
      "Run unavailable. Check the local records or retry after the worker finishes.",
    );
  return response.json();
}

export function Research({ active }: { active: boolean }) {
  const [runs, setRuns] = useState<string[]>([]);
  const [run, setRun] = useState("");
  const [report, setReport] = useState<Report>();
  const [message, setMessage] = useState("");
  const [job, setJob] = useState("");
  const [filters, setFilters] = useState<Record<string, string>>({});
  const [subview, setSubview] = useState<"overview" | "trials" | "exports">(
    "overview",
  );

  useEffect(() => {
    if (!active) return;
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
  }, [active, job]);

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
  }, [run, job, active]);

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
      } catch {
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
  const generatedCount = rows.filter((r) => r.status === "generated").length;
  const scoredCount = rows.filter((r) => r.outcome !== "unknown").length;

  return (
    <div className="page-workspace research">
      <div className="page-inner">
        <div className="page-head">
          <div>
            <span className="editorial-tag">Matched Evaluation</span>
            <h1>Evaluation &amp; Research</h1>
            <p>
              Blinded editor trials on synthetic scenes. Viewing outputs reveals
              method labels; complete independent review before inspecting rows.
            </p>
          </div>
          <div className="insp-row">
            {runs.length > 0 && (
              <label className="insp-row" style={{ gap: "8px" }}>
                <span className="spec-note">Run / configuration</span>
                <select
                  aria-label="Run / configuration"
                  className="field-select"
                  style={{ width: "auto", minWidth: "160px" }}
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
            )}
            <div className="seg-group" role="tablist" aria-label="Research view">
              <button
                type="button"
                role="tab"
                className="seg-btn"
                aria-selected={subview === "overview"}
                onClick={() => setSubview("overview")}
              >
                Overview
              </button>
              <button
                type="button"
                role="tab"
                className="seg-btn"
                aria-selected={subview === "trials"}
                onClick={() => setSubview("trials")}
              >
                Trial details
              </button>
              <button
                type="button"
                role="tab"
                className="seg-btn"
                aria-selected={subview === "exports"}
                onClick={() => setSubview("exports")}
              >
                Pilot &amp; Exports
              </button>
            </div>
          </div>
        </div>

        {message && (
          <p className="notice-warn" role="status">
            {message}
          </p>
        )}

        {subview === "exports" && (
          <div className="editorial-section">
            <div className="insp-row">
              <div>
                <span className="insp-label">Synthetic development pilot</span>
                <p className="spec-note" style={{ marginTop: "4px" }}>
                  Four synthetic scenes · 24 primary editor trials. Uses the local
                  GPU and queues other jobs.
                </p>
              </div>
              <button
                type="button"
                className="btn btn-primary"
                disabled={!!job}
                onClick={async () => {
                  try {
                    const task = await read("jobs/evaluate", {
                      method: "POST",
                      headers: { "Content-Type": "application/json" },
                      body: JSON.stringify({ manifest: "p3-shapes-v1" }),
                    });
                    setJob(task.job_id);
                  } catch {
                    setMessage(
                      "Could not queue pilot. Check worker availability.",
                    );
                  }
                }}
              >
                Run synthetic pilot
              </button>
            </div>
            {report && (
              <div className="insp-row" style={{ justifyContent: "flex-start" }}>
                {["csv", "json"].map((f) => (
                  <a
                    key={f}
                    className="btn btn-secondary"
                    href={"/api/reports/" + report.run_id + "/export?format=" + f}
                    download={report.run_id + "." + f}
                  >
                    <DownloadIcon />
                    Full {f.toUpperCase()}
                  </a>
                ))}
              </div>
            )}
          </div>
        )}

        {!runs.length ? (
          <div className="empty-workspace">
            <p>
              No local reports available. Run the synthetic pilot under Pilot
              &amp; Exports or prepare a Phase 3 / Phase 9 evaluation directory.
            </p>
          </div>
        ) : !report ? (
          <div className="empty-workspace">
            <p>
              Select an evaluation run from <strong>Run / configuration</strong>{" "}
              above to inspect matched comparisons, completion status, and trial
              records.
            </p>
          </div>
        ) : (
          <>
            <div className="kpi-strip">
              <div className="metric-readout">
                <span className="metric-k">Planned trials</span>
                <span className="metric-v">{rows.length}</span>
              </div>
              <div className="metric-readout">
                <span className="metric-k">Generated outputs</span>
                <span className="metric-v">{generatedCount}</span>
              </div>
              <div className="metric-readout">
                <span className="metric-k">Scored ratings</span>
                <span className="metric-v">
                  {scoredCount > 0 ? scoredCount : "Pending"}
                </span>
              </div>
              <div className="metric-readout">
                <span className="metric-k">Run digest</span>
                <span className="metric-v" style={{ fontSize: "13px" }}>
                  {report.config.slice(0, 14)}…
                </span>
              </div>
            </div>

            {Object.entries(report.blockers ?? {}).map(([name, reason]) => (
              <p key={name} className="notice-warn">
                {name} unavailable. {reason}
              </p>
            ))}

            {subview === "overview" && (
              <div className="editorial-section">
                <div className="insp-row">
                  <span className="insp-label">
                    Condition comparisons ({rows.length} planned · {generatedCount}{" "}
                    generated · {scoredCount} scored)
                  </span>
                  <div className="insp-row">
                    {["csv", "json"].map((f) => (
                      <a
                        key={f}
                        className="btn btn-secondary"
                        style={{ height: "32px", fontSize: "12px" }}
                        href={
                          "/api/reports/" + report.run_id + "/export?format=" + f
                        }
                        download={report.run_id + "." + f}
                      >
                        <DownloadIcon />
                        Full {f.toUpperCase()}
                      </a>
                    ))}
                  </div>
                </div>
                <div className="arm-table-grid">
                  {[
                    ...new Set(
                      rows.map(
                        (r) =>
                          r.editor_id + "/" + r.condition_id + "/" + r.method_id,
                      ),
                    ),
                  ].map((key) => {
                    const [editor, condition, method] = key.split("/");
                    const perf = report.editors[editor].performance?.[method];
                    const score =
                      report.editors[editor].by_condition[condition][method];
                    return (
                      <div key={key} className="arm-row-block">
                        <span className="arm-title">
                          {METHOD_NAMES[method] ?? method} ·{" "}
                          {CONDITION_NAMES[condition] ?? condition}
                        </span>
                        <span className="arm-code">
                          {EDITOR_NAMES[editor] ?? editor} ({key})
                        </span>
                        <span className="spec-note">
                          {score.scoreable}/{score.planned} scored
                          {method !== "C1" &&
                            ` · Eligible ${score.eligible} · PSR ${
                              score.psr == null
                                ? "Pending"
                                : (100 * score.psr).toFixed(1) + "%"
                            }`}
                        </span>
                        {perf && (
                          <span className="arm-code">
                            Gen{" "}
                            {perf.mean_generation_seconds == null
                              ? "N/A"
                              : perf.mean_generation_seconds.toFixed(3) + " s"}{" "}
                            · Peak{" "}
                            {perf.peak_allocated_mib == null
                              ? "N/A"
                              : perf.peak_allocated_mib.toFixed(1) + " MiB"}
                          </span>
                        )}
                      </div>
                    );
                  })}
                </div>
                <details className="tech-details">
                  <summary>Full frozen configuration digest</summary>
                  <p className="mono-block">{report.config}</p>
                </details>
              </div>
            )}

            {subview === "trials" && (
              <div className="editorial-section">
                <div className="filter-grid">
                  {keys.map((key) => (
                    <label key={key} className="filter-field">
                      <span>{key.replace("_id", "")}</span>
                      <select
                        className="field-select"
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
                <div className="scroll-table" tabIndex={0}>
                  <table>
                    <thead>
                      <tr>
                        <th>Scene &amp; arm</th>
                        <th>Condition</th>
                        <th>Output</th>
                        <th>Editor time</th>
                        <th>Outcome</th>
                      </tr>
                    </thead>
                    <tbody>
                      {rows.map((row) => (
                        <tr key={row.trial_id}>
                          <td>
                            {row.image_id} ·{" "}
                            {METHOD_NAMES[row.method_id] ?? row.method_id}{" "}
                            <span className="arm-code">({row.method_id})</span>
                          </td>
                          <td>
                            {CONDITION_NAMES[row.condition_id] ?? row.condition_id}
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
                          <td>
                            {row.outcome === "unknown" ? "Pending" : row.outcome}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
