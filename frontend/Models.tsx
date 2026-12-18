import type { Model } from "./Research";

export type HealthInfo = {
  worker: boolean;
  ready: boolean;
  error: string | null;
  device: string;
  torch_version?: string;
  cuda_available?: boolean;
  gpu_name?: string;
};

export function Models({
  health,
  conventional,
  learned,
  v2,
}: {
  health?: HealthInfo;
  conventional?: Model;
  learned?: Model;
  v2?: Model;
}) {
  return (
    <div className="page-workspace">
      <div className="page-inner">
        <div className="page-head">
          <div>
            <span className="editorial-tag">Specification Sheet</span>
            <h1>Models &amp; Runtime</h1>
            <p>
              Local model readiness, execution hardware, and data-retention
              boundaries. Weights load from local storage only.
            </p>
          </div>
        </div>

        <div className="spec-sheet">
          <div className="spec-row">
            <span className="spec-key">Conventional V1</span>
            <span
              className={
                "spec-badge " + (conventional?.ready ? "is-cobalt" : "")
              }
            >
              {conventional?.ready
                ? "Operational"
                : (conventional?.reason ?? "Loading")}
            </span>
            <div>
              <p className="spec-note" style={{ color: "var(--ink)" }}>
                Surrogate VAE optimization with bounded pixel perturbation (Low
                ±2, Standard ±4, High ±8).
              </p>
              {conventional?.model_revision && (
                <p className="mono-block">
                  Revision: {conventional.model_revision}
                </p>
              )}
            </div>
          </div>

          <div className="spec-row">
            <span className="spec-key">Learned C5</span>
            <span className={"spec-badge " + (learned?.ready ? "is-ok" : "")}>
              {learned?.ready ? "Ready" : (learned?.reason ?? "Unavailable")}
            </span>
            <div>
              <p className="spec-note" style={{ color: "var(--ink)" }}>
                Requires an approved architecture adapter and SHA-256 verified
                checkpoint under checkpoints/selected/.
              </p>
              {learned?.checkpoint_id && (
                <p className="mono-block">
                  {learned.architecture} · {learned.checkpoint_id} ·{" "}
                  {learned.state} · {learned.parameters ?? "N/A"} params
                </p>
              )}
            </div>
          </div>

          <div className="spec-row">
            <span className="spec-key">Compression-aware V2</span>
            <span className={"spec-badge " + (v2?.ready ? "is-ok" : "")}>
              {v2?.ready ? "Ready" : (v2?.reason ?? "Unavailable")}
            </span>
            <p className="spec-note" style={{ color: "var(--ink)" }}>
              Disabled until a reviewed compression-aware adapter is registered
              in application code.
            </p>
          </div>

          <div className="spec-row">
            <span className="spec-key">Worker &amp; GPU</span>
            <span className={"spec-badge " + (health?.worker ? "is-ok" : "")}>
              {health?.worker ? "Worker active" : "Offline"}
            </span>
            <p className="spec-note" style={{ color: "var(--ink)" }}>
              Device: {health?.device ? health.device.toUpperCase() : "Unknown"}{" "}
              · {health?.gpu_name ?? "CPU fallback"}
              {health?.torch_version ? ` · PyTorch ${health.torch_version}` : ""}
            </p>
          </div>

          <div className="spec-row">
            <span className="spec-key">Local retention</span>
            <span className="spec-badge">24h auto-purge</span>
            <p className="spec-note" style={{ color: "var(--ink)" }}>
              Uploaded images are stripped of metadata, converted to sRGB, scaled
              to at most 256 px, and stored locally in runtime/app.sqlite. Visual
              similarity scores do not establish protection against editing.
            </p>
          </div>
        </div>

        {learned?.training && (
          <div className="editorial-section">
            <span className="insp-label">
              Training history · {learned.training.run_id} (
              {learned.training.steps} steps · {learned.training.stop_reason})
            </span>
            <div className="scroll-table" tabIndex={0}>
              <table>
                <thead>
                  <tr>
                    <th>Step</th>
                    <th>Training loss</th>
                    <th>Validation loss</th>
                  </tr>
                </thead>
                <tbody>
                  {learned.training.history.map((point) => (
                    <tr key={point.step}>
                      <td>{point.step}</td>
                      <td>{point.train_loss}</td>
                      <td>{point.validation_loss}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
