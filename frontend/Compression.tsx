import { useState } from "react";
import { DownloadIcon } from "./icons";

export type Scores = {
  psnr_db: number | null;
  ssim: number | null;
  rms: number;
  mae: number;
  max_pixel_change: number;
};

export type CompressionReport = {
  method: string;
  preset: { name: string };
  conditions: Record<
    string,
    {
      residual: Scores;
      degradation: Scores;
      settings: {
        size: number[];
        intermediate_size?: number[];
        filter?: string;
        pillow: string;
        quality?: number;
        subsampling?: string;
        jpeg_version?: string;
      };
    }
  >;
};

const COND_LABELS: Record<string, string> = {
  T0: "Original PNG",
  T1: "JPEG 75",
  T2: "Resize 0.5×",
  T3: "JPEG 50",
  T4: "Resize + JPEG 75",
};

export function Compression({
  jobId,
  report,
  onMeasure,
  loading,
  error,
  onGoProtect,
}: {
  jobId?: string;
  report?: CompressionReport;
  onMeasure: () => void;
  loading: boolean;
  error: string;
  onGoProtect: () => void;
}) {
  const [view, setView] = useState<"residual" | "degradation">("residual");
  const [condition, setCondition] = useState("T1");
  const [previewError, setPreviewError] = useState(false);

  if (!jobId) {
    return (
      <div className="page-workspace">
        <div className="page-inner">
          <div className="empty-workspace">
            <span className="editorial-tag">Compression Lab</span>
            <h1>No protected output loaded.</h1>
            <p>
              Protect an image in the Protect workspace first to inspect how
              JPEG re-encoding and resizing affect pixel fidelity and remaining
              perturbation.
            </p>
            <button
              type="button"
              className="btn btn-primary"
              onClick={onGoProtect}
            >
              Go to Protect
            </button>
          </div>
        </div>
      </div>
    );
  }

  if (!report) {
    return (
      <div className="page-workspace">
        <div className="page-inner">
          <div className="page-head">
            <div>
              <span className="editorial-tag">Compression Lab</span>
              <h1>Codec &amp; Resize Analysis</h1>
              <p>
                Measure PNG, JPEG 75, Lanczos 0.5×, JPEG 50, and combined resize
                + JPEG transforms on the active protected image.
              </p>
            </div>
            <button
              type="button"
              className="btn btn-primary"
              disabled={loading}
              onClick={onMeasure}
            >
              {loading ? "Measuring…" : "Run Compression Lab"}
            </button>
          </div>
          {error && (
            <p className="notice-error" role="alert">
              {error}
            </p>
          )}
          <div className="empty-workspace">
            <p>
              Run Compression Lab to compute residual and transform-loss metrics
              for the current saved pair. Larger remaining pixel differences do
              not establish stronger protection against editing.
            </p>
          </div>
        </div>
      </div>
    );
  }

  const jpeg = report.conditions.T1.settings;
  const resize = report.conditions.T2.settings;
  const preview = "/api/jobs/" + jobId + "/compression/" + condition;
  const entries = Object.entries(report.conditions);
  const maxPeak = Math.max(
    1,
    ...entries.map(([, row]) => row[view].max_pixel_change),
  );

  return (
    <div className="page-workspace lab">
      <div className="page-inner">
        <div className="page-head">
          <div>
            <span className="editorial-tag">
              {report.method} · {report.preset.name}
            </span>
            <h1>Compression Analysis</h1>
            <p>
              {view === "residual"
                ? "Clean vs. protected images after identical transforms."
                : "Protected PNG vs. its own transformed copy."}
            </p>
          </div>
          <div className="insp-row">
            <div className="seg-group" role="group" aria-label="Comparison basis">
              <button
                type="button"
                className="seg-btn"
                aria-pressed={view === "residual"}
                onClick={() => setView("residual")}
              >
                Remaining difference
              </button>
              <button
                type="button"
                className="seg-btn"
                aria-pressed={view === "degradation"}
                onClick={() => setView("degradation")}
              >
                Transform loss
              </button>
            </div>
            <a
              className="btn btn-secondary"
              href={"/api/jobs/" + jobId + "/compression"}
              download="compression.json"
            >
              <DownloadIcon />
              Download JSON
            </a>
          </div>
        </div>

        <div className="split-workspace">
          <div className="editorial-section">
            <div className="insp-row">
              <span className="insp-label">Visual comparison</span>
              <label className="insp-row" style={{ gap: "8px" }}>
                <span className="spec-note">Transform</span>
                <select
                  aria-label="Preview transform"
                  className="field-select"
                  style={{ width: "auto" }}
                  value={condition}
                  onChange={(e) => {
                    setPreviewError(false);
                    setCondition(e.target.value);
                  }}
                >
                  {Object.keys(report.conditions).map((key) => (
                    <option key={key} value={key}>
                      {key} · {COND_LABELS[key] ?? key}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className="pair-grid" key={condition + view}>
              <figure className="pair-figure">
                <img
                  alt="Comparison reference"
                  onError={() => setPreviewError(true)}
                  src={
                    view === "residual"
                      ? preview + "/clean"
                      : "/api/artifacts/" + jobId
                  }
                />
                <figcaption>
                  {view === "residual" ? condition + " · Clean" : "Protected PNG"}
                </figcaption>
              </figure>
              <figure className="pair-figure">
                <img
                  alt="Transformed protected image"
                  onError={() => setPreviewError(true)}
                  src={preview + "/protected"}
                />
                <figcaption>{condition} · Protected</figcaption>
              </figure>
            </div>
            {previewError && (
              <p className="notice-error" role="alert">
                Preview unavailable. Choose another transform or reload.
              </p>
            )}
            <p className="mono-block">
              Pillow {jpeg.pillow} · JPEG {jpeg.jpeg_version} · {jpeg.subsampling}{" "}
              · {resize.filter} {resize.size.join("×")} →{" "}
              {resize.intermediate_size?.join("×")} → {resize.size.join("×")}
            </p>
          </div>

          <div className="editorial-section">
            <span className="insp-label">
              Peak channel delta by transform (0–255)
            </span>
            <svg
              viewBox="0 0 360 124"
              width="100%"
              height="124"
              role="img"
              aria-label="Peak pixel change chart across compression transforms"
            >
              {entries.map(([key, row], idx) => {
                const peak = row[view].max_pixel_change;
                const y = 6 + idx * 23;
                const w = Math.max(4, Math.round((peak / maxPeak) * 196));
                const active = key === condition;
                return (
                  <g key={key}>
                    <text
                      x="0"
                      y={y + 13}
                      fill="#181818"
                      fontSize="11"
                      fontWeight={active ? "700" : "500"}
                      fontFamily="ui-monospace, monospace"
                    >
                      {key}
                    </text>
                    <rect
                      x="30"
                      y={y + 2}
                      width="196"
                      height="13"
                      fill="#d9d9d9"
                      stroke="#181818"
                      strokeWidth="1"
                    />
                    <rect
                      x="30"
                      y={y + 2}
                      width={w}
                      height="13"
                      fill={active ? "#2548d8" : "#181818"}
                    />
                    <text
                      x="236"
                      y={y + 13}
                      fill="#181818"
                      fontSize="11"
                      fontFamily="ui-monospace, monospace"
                    >
                      Peak {peak} · MAE {row[view].mae.toFixed(2)}
                    </text>
                  </g>
                );
              })}
            </svg>

            <div className="scroll-table" tabIndex={0}>
              <table>
                <thead>
                  <tr>
                    {["Transform", "PSNR (dB)", "SSIM", "RMS", "MAE", "Peak"].map(
                      (label) => (
                        <th key={label}>{label}</th>
                      ),
                    )}
                  </tr>
                </thead>
                <tbody>
                  {entries.map(([key, row]) => {
                    const m = row[view];
                    const s = row.settings;
                    return (
                      <tr
                        key={key}
                        className={key === condition ? "is-active" : undefined}
                        onClick={() => {
                          setPreviewError(false);
                          setCondition(key);
                        }}
                        style={{ cursor: "pointer" }}
                      >
                        <th scope="row">
                          {key} ·{" "}
                          <span>
                            {s.filter ? "Resize" + (s.quality ? " + " : "") : ""}
                            {s.quality
                              ? "JPEG " + s.quality
                              : key === "T0"
                                ? "Original PNG"
                                : ""}
                          </span>
                        </th>
                        <td>{m.psnr_db?.toFixed(2) ?? "∞"}</td>
                        <td>{m.ssim?.toFixed(4) ?? "N/A"}</td>
                        <td>{m.rms.toFixed(2)}</td>
                        <td>{m.mae.toFixed(2)}</td>
                        <td>{m.max_pixel_change}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <p className="spec-note">
              RMS, MAE, and peak use the 0–255 scale. ∞ means identical pixels.
              Larger remaining pixel differences do not establish stronger
              protection against editing.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
