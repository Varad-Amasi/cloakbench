import { type CSSProperties, type ReactNode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";
import { Compression, type CompressionReport } from "./Compression";
import { Models, type HealthInfo } from "./Models";
import { Research, type Model } from "./Research";
import {
  CompressionIcon,
  DownloadIcon,
  ProtectIcon,
  ResearchIcon,
  SpecIcon,
  TrashIcon,
  UploadFrameIcon,
} from "./icons";

type Asset = {
  asset_id: string;
  source_width: number;
  source_height: number;
  width: number;
  height: number;
};
type Result = {
  method: string;
  checkpoint_id?: string;
  preset: { name: string };
  model_revision: string;
  psnr_db: number;
  ssim: number | null;
  max_pixel_change: number;
  rms?: number;
  mean_pixel_change: number;
  elapsed_seconds: number;
};
type Job = {
  job_id: string;
  state: string;
  stage?: string;
  completed?: number;
  total?: number;
  result?: Result;
  error?: { code: string };
};
type Session = { asset?: Asset; job?: Job };
type Workspace = "protect" | "compression" | "research" | "models";
type CanvasView = "original" | "protected" | "compare" | "difference" | "previous";
type ZoomMode = "fit" | "100" | "200";

const PRESET_SPECS: Record<string, string> = {
  low: "Low · ±2/255 bound · 10 steps · highest visual fidelity",
  standard: "Standard · ±4/255 bound · 20 steps · balanced perturbation",
  high: "High · ±8/255 bound · 30 steps · stronger perturbation, lower SSIM",
};

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const ALLOWED_MIME = new Set(["image/jpeg", "image/png", "image/webp"]);

class Missing extends Error {}

async function api<T>(
  path: string,
  method = "GET",
  body?: FormData | string,
): Promise<T> {
  const response = await fetch("/api/" + path, {
    method,
    body,
    headers:
      typeof body === "string" ? { "Content-Type": "application/json" } : {},
  });
  if (response.status === 404)
    throw new Missing("This local item expired or was deleted.");
  if (!response.ok)
    throw Error((await response.json()).detail || "Request failed");
  return response.status === 204 ? (null as T) : response.json();
}

async function restore(key: string, preferred?: string): Promise<Session> {
  const asset = await api<Asset & { job_ids: string[] }>("assets/" + key);
  const ids = asset.job_ids;
  if (preferred && ids.includes(preferred))
    ids.unshift(...ids.splice(ids.indexOf(preferred), 1));
  for (const id of ids) {
    try {
      return { asset, job: await api<Job>("jobs/" + id) };
    } catch (error) {
      if (!(error instanceof Missing)) throw error;
    }
  }
  return { asset };
}

function savedKey() {
  try {
    const key = JSON.parse(localStorage.cloakguard || "{}")?.asset?.asset_id;
    return typeof key === "string" && /^[a-f0-9]{32}$/.test(key)
      ? key
      : undefined;
  } catch {
    return undefined;
  }
}

function formatJobStatus(job: Job): string {
  if (job.state === "succeeded") return "Protection complete";
  if (job.state === "failed")
    return `Failed (${job.error?.code ?? "ERROR"}) · Delete files and retry`;
  if (job.stage === "optimization" && job.total)
    return `Optimizing perturbations (${job.completed ?? 0} / ${job.total})`;
  if (job.stage === "verifying") return "Verifying output bounds…";
  if (job.stage === "preparing") return "Preparing canonical image…";
  return "Queued for local worker…";
}

function App() {
  const [{ asset, job }, setSession] = useState<Session>({});
  const [initialKey, setInitialKey] = useState(savedKey);
  const [health, setHealth] = useState<HealthInfo>();
  const [conventional, setConventional] = useState<Model & { model_revision?: string }>();
  const [v2, setV2] = useState<Model>();
  const [learned, setLearned] = useState<Model>();
  const [method, setMethod] = useState("conventional");
  const [previous, setPrevious] = useState<Job>();
  const [presets, setPresets] = useState(["low", "standard", "high"]);
  const [preset, setPreset] = useState("standard");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);

  const [workspace, setWorkspace] = useState<Workspace>("protect");
  const [canvasView, setCanvasView] = useState<CanvasView>("original");
  const [zoom, setZoom] = useState<ZoomMode>("fit");
  const [wipe, setWipe] = useState(50);
  const [draggingFile, setDraggingFile] = useState(false);
  const [draggingSplit, setDraggingSplit] = useState(false);

  const [compReport, setCompReport] = useState<CompressionReport>();
  const [compLoading, setCompLoading] = useState(false);
  const [compError, setCompError] = useState("");

  const compareRef = useRef<HTMLDivElement>(null);
  const active = job?.state === "queued" || job?.state === "running";
  const result = job?.result;
  const lastResultJobRef = useRef<string | undefined>(undefined);

  useEffect(() => {
    if (result && job && lastResultJobRef.current !== job.job_id) {
      lastResultJobRef.current = job.job_id;
      setCanvasView("protected");
      setCompReport(undefined);
      setCompError("");
    }
    if (!job) {
      lastResultJobRef.current = undefined;
      if (canvasView !== "original") setCanvasView("original");
      setCompReport(undefined);
      setCompError("");
    }
  }, [job, result, canvasView]);

  function save(next: Session) {
    if (!next.asset || !next.job) setPrevious(undefined);
    setSession(next);
    try {
      if (next.asset)
        localStorage.cloakguard = JSON.stringify({
          asset: { asset_id: next.asset.asset_id },
        });
      else if (savedKey() === asset?.asset_id)
        localStorage.removeItem("cloakguard");
    } catch {
      setMessage(
        "Browser storage unavailable. Keep this tab open to manage your files.",
      );
    }
  }

  function handleFileUpload(file?: File) {
    if (!file) return;
    if (file.type && !ALLOWED_MIME.has(file.type)) {
      setMessage("Unsupported file type. Choose a still PNG, JPEG or WebP image.");
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setMessage("Upload exceeds the 10 MiB local limit.");
      return;
    }
    run(async () => {
      const form = new FormData();
      form.append("file", file);
      const uploaded = await api<Asset>("assets", "POST", form);
      setCanvasView("original");
      save({ asset: uploaded });
    });
  }

  useEffect(() => {
    let stopped = false;
    async function poll() {
      try {
        const h = await api<HealthInfo>("health");
        if (!stopped) setHealth(h);
      } catch {
        if (!stopped) setHealth(undefined);
      }
      try {
        const methods = await api<{
          conventional: Model & { model_revision?: string };
          learned: Model;
          compression_aware: Model;
        }>("capabilities");
        if (!stopped) {
          setConventional(methods.conventional);
          setV2(methods.compression_aware);
          setLearned(methods.learned);
          setPresets(methods.conventional.presets);
        }
      } catch {
        if (!stopped) {
          setConventional(undefined);
          setV2(undefined);
          setLearned(undefined);
        }
      }
    }
    poll();
    const timer = setInterval(poll, 3000);
    return () => {
      stopped = true;
      clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    const key = initialKey || asset?.asset_id;
    if (!key || busy) return;
    let stopped = false;
    let timer: number;
    async function refresh(id: string) {
      try {
        const next = await restore(id, job?.job_id);
        if (!stopped) {
          setSession(next);
          setInitialKey(undefined);
          setMessage((prev) =>
            prev.startsWith("Unable to read status") ? "" : prev,
          );
        }
      } catch (e) {
        if (stopped) return;
        if (e instanceof Missing) {
          if (savedKey() === id) localStorage.removeItem("cloakguard");
          setSession({});
          setInitialKey(undefined);
          setMessage(e.message);
        } else {
          setMessage("Unable to read status. Retrying…");
          timer = window.setTimeout(() => refresh(id), 1500);
        }
      }
    }
    timer = window.setTimeout(
      () => refresh(key),
      initialKey ? 0 : active ? 500 : 3000,
    );
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [job, active, asset, initialKey, busy]);

  async function run(action: () => Promise<void>) {
    setBusy(true);
    setMessage("");
    try {
      await action();
    } catch (e) {
      if (e instanceof Missing) save({});
      setMessage(e instanceof Error ? e.message : "Try again");
    } finally {
      setBusy(false);
    }
  }

  async function measureCompression() {
    if (!job) return;
    setCompLoading(true);
    setCompError("");
    try {
      setCompReport(await api<CompressionReport>("jobs/" + job.job_id + "/compression"));
    } catch {
      setCompError("Unable to measure the saved pair. Check the server and retry.");
    } finally {
      setCompLoading(false);
    }
  }

  function updateWipeFromPointer(clientX: number) {
    const rect = compareRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const next = Math.round(((clientX - rect.left) / rect.width) * 100);
    setWipe(Math.max(0, Math.min(100, next)));
  }

  const selected =
    method === "learned"
      ? learned
      : method === "compression_aware"
        ? v2
        : undefined;
  const ready =
    health?.worker &&
    (method === "conventional"
      ? health.ready
      : selected?.ready && selected.presets.includes(preset));

  const filledTicks = result
    ? 10
    : active && job?.total
      ? Math.max(1, Math.min(10, Math.round(((job.completed ?? 0) / job.total) * 10)))
      : active
        ? 1
        : 0;

  const navItems: { id: Workspace; label: string; icon: ReactNode }[] = [
    { id: "protect", label: "Protect", icon: <ProtectIcon /> },
    { id: "compression", label: "Compression", icon: <CompressionIcon /> },
    { id: "research", label: "Research", icon: <ResearchIcon /> },
    { id: "models", label: "Models", icon: <SpecIcon /> },
  ];

  // Identical stage box dimensions across Original / Protected / Compare / Difference / Previous
  const stageStyle: CSSProperties | undefined = asset
    ? zoom === "100"
      ? { width: asset.width + "px", height: asset.height + "px" }
      : zoom === "200"
        ? { width: asset.width * 2 + "px", height: asset.height * 2 + "px" }
        : {
            width:
              asset.width >= asset.height
                ? "var(--stage-side)"
                : `calc(var(--stage-side) * ${asset.width / asset.height})`,
            height:
              asset.height >= asset.width
                ? "var(--stage-side)"
                : `calc(var(--stage-side) * ${asset.height / asset.width})`,
          }
    : undefined;

  const activePresets =
    method !== "conventional" ? (selected?.presets ?? []) : presets;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="wordmark">
            cloakguard<span className="wordmark-dot">.</span>
          </span>
          {asset && (
            <span className="dim-badge">
              {asset.source_width}×{asset.source_height} → {asset.width}×
              {asset.height} RGB
            </span>
          )}
        </div>

        <nav className="nav-tabs" role="tablist" aria-label="Workspaces">
          {navItems.map((item) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              className="nav-tab"
              aria-selected={workspace === item.id}
              onClick={() => setWorkspace(item.id)}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <span
          className={
            "status-dot " +
            (ready ? "is-ready" : health?.error ? "is-error" : "")
          }
        >
          {ready
            ? "Local · " + health.device.toUpperCase()
            : health?.error || (health?.worker ? "Loading…" : "Offline")}
        </span>
      </header>

      <main className="workspace-body">
        {workspace === "protect" && (
          <div className="workspace-view" key="protect">
            <div className="protect-studio">
              <section className="canvas-pane" aria-label="Image canvas">
                <div className="canvas-toolbar">
                  <div className="seg-group" role="group" aria-label="Canvas mode">
                    <button
                      type="button"
                      className="seg-btn"
                      disabled={!asset}
                      aria-pressed={canvasView === "original"}
                      onClick={() => setCanvasView("original")}
                    >
                      Original
                    </button>
                    <button
                      type="button"
                      className="seg-btn"
                      disabled={!result}
                      aria-pressed={canvasView === "protected"}
                      onClick={() => setCanvasView("protected")}
                    >
                      Protected
                    </button>
                    <button
                      type="button"
                      className="seg-btn"
                      disabled={!result}
                      aria-pressed={canvasView === "compare"}
                      onClick={() => setCanvasView("compare")}
                    >
                      Compare
                    </button>
                    <button
                      type="button"
                      className="seg-btn"
                      disabled={!result}
                      aria-pressed={canvasView === "difference"}
                      onClick={() => setCanvasView("difference")}
                    >
                      Difference
                    </button>
                    {previous?.result && previous.job_id !== job?.job_id && (
                      <button
                        type="button"
                        className="seg-btn"
                        aria-pressed={canvasView === "previous"}
                        onClick={() => setCanvasView("previous")}
                      >
                        Previous
                      </button>
                    )}
                  </div>

                  <div className="seg-group" role="group" aria-label="Canvas zoom">
                    {(["fit", "100", "200"] as ZoomMode[]).map((z) => (
                      <button
                        key={z}
                        type="button"
                        className="seg-btn"
                        disabled={!asset}
                        aria-pressed={zoom === z}
                        onClick={() => setZoom(z)}
                      >
                        {z === "fit" ? "Fit" : z + "%"}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="canvas-stage">
                  {initialKey ? (
                    <p className="spec-note" role="status">
                      Restoring workspace…
                    </p>
                  ) : !asset ? (
                    <div className="empty-stage">
                      <div className="editorial-head">
                        <span className="editorial-tag">Local Studio · V1</span>
                        <h1 className="editorial-title">
                          Bounded adversarial cloaking on your own hardware.
                        </h1>
                        <p className="editorial-sub">
                          Images stay local, metadata is stripped, and canonical
                          PNGs are scaled to at most 256 px before optimization.
                        </p>
                      </div>
                      <label
                        className={
                          "drop-canvas " + (draggingFile ? "is-dragging" : "")
                        }
                        onDragOver={(e) => {
                          e.preventDefault();
                          setDraggingFile(true);
                        }}
                        onDragLeave={() => setDraggingFile(false)}
                        onDrop={(e) => {
                          e.preventDefault();
                          setDraggingFile(false);
                          handleFileUpload(e.dataTransfer.files?.[0]);
                        }}
                      >
                        <input
                          className="sr-only-file"
                          type="file"
                          accept="image/jpeg,image/png,image/webp"
                          disabled={busy}
                          onChange={(e) => {
                            const file = e.target.files?.[0];
                            e.target.value = "";
                            handleFileUpload(file);
                          }}
                        />
                        <span className="drop-icon">
                          <UploadFrameIcon />
                        </span>
                        <span className="drop-copy">
                          <span className="drop-title">
                            Drop a PNG, JPEG or WebP
                          </span>
                          <span className="drop-sub">
                            10 MiB / 16 MP maximum · Auto-purged after 24 hours
                          </span>
                        </span>
                        <span className="drop-btn">Choose image</span>
                      </label>
                    </div>
                  ) : canvasView === "compare" && result && job ? (
                    <div
                      ref={compareRef}
                      style={stageStyle}
                      className={
                        "stage-box compare-box " +
                        (zoom === "fit" ? "fit-box " : "") +
                        (zoom === "200" ? "zoom-200" : "")
                      }
                      onPointerDown={(e) => {
                        setDraggingSplit(true);
                        (e.currentTarget as HTMLDivElement).setPointerCapture(
                          e.pointerId,
                        );
                        updateWipeFromPointer(e.clientX);
                      }}
                      onPointerMove={(e) => {
                        if (draggingSplit) updateWipeFromPointer(e.clientX);
                      }}
                      onPointerUp={() => setDraggingSplit(false)}
                    >
                      <img
                        alt="Canonical original"
                        src={"/api/artifacts/" + asset.asset_id}
                      />
                      <img
                        alt="Protected result"
                        src={"/api/artifacts/" + job.job_id}
                        style={{ clipPath: `inset(0 0 0 ${wipe}%)` }}
                      />
                      <div
                        className="compare-divider"
                        role="slider"
                        tabIndex={0}
                        aria-label="Before and after comparison divider"
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={wipe}
                        style={{ left: `${wipe}%` }}
                        onKeyDown={(e) => {
                          if (e.key === "ArrowLeft") {
                            e.preventDefault();
                            setWipe((w) => Math.max(0, w - 5));
                          } else if (e.key === "ArrowRight") {
                            e.preventDefault();
                            setWipe((w) => Math.min(100, w + 5));
                          } else if (e.key === "Home") {
                            e.preventDefault();
                            setWipe(0);
                          } else if (e.key === "End") {
                            e.preventDefault();
                            setWipe(100);
                          }
                        }}
                      >
                        <span className="compare-handle" aria-hidden="true">
                          ⇄
                        </span>
                      </div>
                      <span className="compare-tag left">Original</span>
                      <span className="compare-tag right">
                        Protected ({wipe}%)
                      </span>
                    </div>
                  ) : (
                    <div
                      style={stageStyle}
                      className={
                        "stage-box " +
                        (zoom === "fit" ? "fit-box " : "") +
                        (zoom === "200" ? "zoom-200" : "")
                      }
                    >
                      {canvasView === "original" && (
                        <img
                          alt="Canonical original"
                          src={"/api/artifacts/" + asset.asset_id}
                        />
                      )}
                      {canvasView === "protected" && result && job && (
                        <img
                          alt="Protected result"
                          src={"/api/artifacts/" + job.job_id}
                        />
                      )}
                      {canvasView === "difference" && result && job && (
                        <img
                          alt="Amplified difference"
                          src={"/api/artifacts/" + job.job_id + "?view=difference"}
                        />
                      )}
                      {canvasView === "previous" && previous?.result && (
                        <img
                          alt="Previous method"
                          src={"/api/artifacts/" + previous.job_id}
                          onError={() => setPrevious(undefined)}
                        />
                      )}
                    </div>
                  )}
                </div>

                <div className="canvas-caption-bar">
                  <span>
                    {!asset
                      ? "Local-only · No external transmission"
                      : canvasView === "original"
                        ? "Canonical original · RGB"
                        : canvasView === "protected" && result
                          ? `Protected · ${
                              result.checkpoint_id ??
                              (result.method === "compression_aware" ? "V2" : "V1")
                            } · ${result.preset.name}`
                          : canvasView === "difference"
                            ? "Max channel difference × 30"
                            : canvasView === "compare"
                              ? "Drag divider or use Left / Right keys"
                              : previous?.result
                                ? `Previous · ${previous.result.preset.name} · ${previous.result.elapsed_seconds.toFixed(2)} s`
                                : ""}
                  </span>
                  <span>Protection against editing is unproven</span>
                </div>
              </section>

              <aside className="inspector" aria-label="Protection inspector">
                {health?.error && (
                  <div className="insp-section">
                    <p className="notice-error" role="alert">
                      Check the local encoder cache and available memory, then
                      restart the server.
                    </p>
                  </div>
                )}

                <div className="insp-section">
                  <div className="insp-row">
                    <span className="insp-label">Protection method</span>
                    <span className="arm-code">
                      {method === "learned"
                        ? "C5"
                        : method === "compression_aware"
                          ? "V2"
                          : "V1"}
                    </span>
                  </div>

                  {(!job || result) && (
                    <>
                      {(learned?.ready ||
                        v2?.ready ||
                        method !== "conventional") && (
                        <select
                          className="field-select"
                          aria-label="Method"
                          value={method}
                          onChange={(e) => {
                            setMethod(e.target.value);
                            setPreset(
                              e.target.value === "learned"
                                ? learned!.presets[0]
                                : e.target.value === "compression_aware"
                                  ? v2!.presets[0]
                                  : "standard",
                            );
                          }}
                        >
                          <option value="conventional">Conventional V1</option>
                          <option disabled={!v2?.ready} value="compression_aware">
                            Compression-aware V2
                          </option>
                          <option disabled={!learned?.ready} value="learned">
                            Learned C5
                          </option>
                        </select>
                      )}

                      <span className="insp-label">Strength preset</span>
                      <div
                        className="preset-seg"
                        role="group"
                        aria-label="Protection preset"
                      >
                        {activePresets.map((p) => (
                          <button
                            key={p}
                            type="button"
                            className="preset-btn"
                            aria-pressed={preset === p}
                            onClick={() => setPreset(p)}
                          >
                            {p}
                          </button>
                        ))}
                      </div>
                      {method === "conventional" && PRESET_SPECS[preset] && (
                        <p className="spec-note">{PRESET_SPECS[preset]}</p>
                      )}
                    </>
                  )}

                  {asset ? (
                    <div style={{ display: "grid", gap: "10px", marginTop: "4px" }}>
                      {(!job || result) && (
                        <button
                          type="button"
                          className="btn btn-primary btn-block"
                          disabled={busy || !ready}
                          onClick={() =>
                            run(async () => {
                              if (result) setPrevious(job);
                              save({
                                asset,
                                job: await api<Job>(
                                  "jobs/protect",
                                  "POST",
                                  JSON.stringify({
                                    asset_id: asset.asset_id,
                                    method,
                                    preset,
                                  }),
                                ),
                              });
                            })
                          }
                        >
                          {result ? "Run comparison" : "Protect image"}
                        </button>
                      )}
                      <div className="btn-row">
                        {result && job ? (
                          <a
                            className="btn btn-secondary"
                            href={"/api/artifacts/" + job.job_id}
                            download="cloakguard.png"
                          >
                            <DownloadIcon />
                            Download PNG
                          </a>
                        ) : (
                          <span />
                        )}
                        <button
                          type="button"
                          className="btn btn-danger"
                          disabled={active || busy}
                          onClick={() =>
                            run(async () => {
                              if (job) {
                                try {
                                  await api("jobs/" + job.job_id, "DELETE");
                                } catch (error) {
                                  if (!(error instanceof Missing)) throw error;
                                }
                                save({ asset });
                              }
                              const remaining = await restore(asset.asset_id);
                              if (remaining.job) {
                                save(remaining);
                                setMessage(
                                  "Another job uses this image. Review it before deleting.",
                                );
                                return;
                              }
                              await api("assets/" + asset.asset_id, "DELETE");
                              save({});
                            })
                          }
                        >
                          <TrashIcon />
                          Delete files
                        </button>
                      </div>
                    </div>
                  ) : (
                    <p className="spec-note">
                      Load an image on the canvas to configure strength and run
                      conventional V1 optimization.
                    </p>
                  )}
                </div>

                {job && (
                  <div className="insp-section">
                    <span className="insp-label">Processing status</span>
                    <p className="spec-note" role="status" style={{ color: "var(--ink)", fontWeight: 600 }}>
                      {formatJobStatus(job)}
                    </p>
                    {(active || result) && (
                      <div className="seg-progress" aria-hidden="true">
                        {Array.from({ length: 10 }, (_, idx) => (
                          <span
                            key={idx}
                            className={
                              "seg-tick " + (idx < filledTicks ? "is-filled" : "")
                            }
                          />
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {result && (
                  <article className="insp-section metrics-reveal">
                    <span className="insp-label">Image fidelity</span>
                    <div className="metric-pair">
                      <div className="metric-readout">
                        <span className="metric-k">PSNR</span>
                        <span className="metric-v">
                          {result.psnr_db.toFixed(2)} dB
                        </span>
                      </div>
                      <div className="metric-readout">
                        <span className="metric-k">SSIM</span>
                        <span className="metric-v">
                          {result.ssim?.toFixed(4) ?? "unavailable"}
                        </span>
                      </div>
                      <div className="metric-readout">
                        <span className="metric-k">Max change</span>
                        <span className="metric-v">
                          {result.max_pixel_change}/255
                        </span>
                      </div>
                      <div className="metric-readout">
                        <span className="metric-k">MAE / RMS</span>
                        <span className="metric-v">
                          {result.mean_pixel_change.toFixed(2)} /{" "}
                          {result.rms == null ? "N/A" : result.rms.toFixed(2)}
                        </span>
                      </div>
                    </div>
                    {(result.psnr_db < 35 ||
                      (result.ssim != null && result.ssim < 0.95)) && (
                      <p className="notice-warn">
                        Review the preview.{" "}
                        {result.psnr_db < 35 && "PSNR below 35 dB. "}
                        {result.ssim != null &&
                          result.ssim < 0.95 &&
                          "SSIM below 0.95."}
                      </p>
                    )}
                    <details className="tech-details">
                      <summary>Technical details</summary>
                      <p className="mono-block">
                        Elapsed: {result.elapsed_seconds.toFixed(2)} s
                        <br />
                        Revision: {result.model_revision}
                        <br />
                        Quality scores measure visual similarity only; editing
                        prevention is unproven.
                      </p>
                    </details>
                  </article>
                )}

                {message && (
                  <div className="insp-section">
                    <p className="notice-error" role="alert">
                      {message}
                    </p>
                  </div>
                )}
              </aside>
            </div>
          </div>
        )}

        {workspace === "compression" && (
          <div className="workspace-view" key="compression">
            <Compression
              jobId={result && job ? job.job_id : undefined}
              report={compReport}
              onMeasure={measureCompression}
              loading={compLoading}
              error={compError}
              onGoProtect={() => setWorkspace("protect")}
            />
          </div>
        )}

        {workspace === "research" && (
          <div className="workspace-view" key="research">
            <Research active={workspace === "research"} />
          </div>
        )}

        {workspace === "models" && (
          <div className="workspace-view" key="models">
            <Models
              health={health}
              conventional={conventional}
              learned={learned}
              v2={v2}
            />
          </div>
        )}
      </main>

      <nav className="mobile-nav" role="tablist" aria-label="Mobile workspaces">
        {navItems.map((item) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            className="nav-tab"
            aria-selected={workspace === item.id}
            onClick={() => setWorkspace(item.id)}
          >
            {item.icon}
            <span>{item.label}</span>
          </button>
        ))}
      </nav>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
