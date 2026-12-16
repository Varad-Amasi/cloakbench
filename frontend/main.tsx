import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";
import { Research, type Model } from "./Research";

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
type Health = {
  worker: boolean;
  ready: boolean;
  error: string | null;
  device: string;
};
type Session = { asset?: Asset; job?: Job };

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
      // A job may expire after we read the asset's list.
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

type Scores = {
  psnr_db: number | null;
  ssim: number | null;
  rms: number;
  mae: number;
  max_pixel_change: number;
};
type Report = {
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

function CompressionLab({ id }: { id: string }) {
  const [report, setReport] = useState<Report>();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [view, setView] = useState<"residual" | "degradation">("residual");
  const [condition, setCondition] = useState("T1");
  const [previewError, setPreviewError] = useState(false);
  async function measure() {
    setLoading(true);
    setError("");
    try {
      setReport(await api<Report>("jobs/" + id + "/compression"));
    } catch {
      setError("Unable to measure the saved pair. Check the server and retry.");
    } finally {
      setLoading(false);
    }
  }
  if (!report)
    return (
      <div>
        <button disabled={loading} onClick={measure}>
          {loading ? "Measuring…" : "Run Compression Lab"}
        </button>
        {error && <p role="alert">{error}</p>}
      </div>
    );
  const jpeg = report.conditions.T1.settings;
  const resize = report.conditions.T2.settings;
  const preview = "/api/jobs/" + id + "/compression/" + condition;
  return (
    <div className="lab">
      <small>
        {report.method} · {report.preset.name}
      </small>
      <h2>Compression Lab</h2>
      <div className="actions">
        <button
          aria-pressed={view === "residual"}
          onClick={() => setView("residual")}
        >
          Remaining difference
        </button>
        <button
          aria-pressed={view === "degradation"}
          onClick={() => setView("degradation")}
        >
          Transform loss
        </button>
      </div>
      <p>
        {view === "residual"
          ? "Clean and protected images after the same transform."
          : "Protected PNG compared with its transformed copy."}
      </p>
      <label>
        Preview{" "}
        <select
          value={condition}
          onChange={(e) => {
            setPreviewError(false);
            setCondition(e.target.value);
          }}
        >
          {Object.keys(report.conditions).map((key) => (
            <option key={key}>{key}</option>
          ))}
        </select>
      </label>
      <section key={condition + view}>
        <figure>
          <img
            alt="Comparison reference"
            onError={() => setPreviewError(true)}
            src={
              view === "residual" ? preview + "/clean" : "/api/artifacts/" + id
            }
          />
          <figcaption>
            {view === "residual" ? condition + " · Clean" : "Protected PNG"}
          </figcaption>
        </figure>
        <figure>
          <img
            alt="Transformed protected image"
            onError={() => setPreviewError(true)}
            src={preview + "/protected"}
          />
          <figcaption>{condition} · Protected</figcaption>
        </figure>
      </section>
      {previewError && (
        <p role="alert">
          Preview unavailable. Choose another transform or reload.
        </p>
      )}
      <div className="scroll" tabIndex={0}>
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
            {Object.entries(report.conditions).map(([key, row]) => {
              const m = row[view];
              const s = row.settings;
              return (
                <tr key={key}>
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
      <p>
        RMS, mean absolute error and peak use the 0–255 channel scale. ∞ means
        identical pixels. SSIM needs both sides to be at least 7 pixels.
      </p>
      <p>
        Pillow {jpeg.pillow} · JPEG {jpeg.jpeg_version} · {jpeg.subsampling} ·{" "}
        {resize.filter} {resize.size.join("×")} →{" "}
        {resize.intermediate_size?.join("×")} → {resize.size.join("×")}
      </p>
      <a href={"/api/jobs/" + id + "/compression"} download="compression.json">
        Download JSON
      </a>
    </div>
  );
}

function App() {
  const [{ asset, job }, setSession] = useState<Session>({});
  const [initialKey, setInitialKey] = useState(savedKey);
  const [health, setHealth] = useState<Health>();
  const [v2, setV2] = useState<Model>();
  const [learned, setLearned] = useState<Model>();
  const [method, setMethod] = useState("conventional");
  const [previous, setPrevious] = useState<Job>();
  const [presets, setPresets] = useState(["low", "standard", "high"]);
  const [preset, setPreset] = useState("standard");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const active = job?.state === "queued" || job?.state === "running";
  const result = job?.result;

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
  useEffect(() => {
    let stopped = false;
    async function poll() {
      try {
        const h = await api<Health>("health");
        if (!stopped) setHealth(h);
      } catch {
        if (!stopped) setHealth(undefined);
      }
      try {
        const methods = await api<{
          conventional: { presets: string[] };
          learned: Model;
          compression_aware: Model;
        }>("capabilities");
        if (!stopped) {
          setV2(methods.compression_aware);
          setLearned(methods.learned);
          setPresets(methods.conventional.presets);
        }
      } catch {
        if (!stopped) setV2(undefined);
        if (!stopped) setLearned(undefined);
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
          setMessage((previous) =>
            previous.startsWith("Unable to read status") ? "" : previous,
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
  return (
    <main>
      <header>
        <strong>◈ CloakGuard</strong>
        <span>
          {ready
            ? "● Local · " + health.device.toUpperCase()
            : health?.error ||
              (health?.worker ? "Loading encoder…" : "Worker offline")}
        </span>
      </header>
      <small>
        EXPERIMENTAL /{" "}
        {method === "learned"
          ? "C5"
          : method === "compression_aware"
            ? "V2"
            : "V1"}
      </small>
      <h1>Protect an image</h1>
      {v2 && !v2.ready && <p>V2 · {v2.reason}</p>}
      {learned && !learned.ready && <p>Learned · {learned.reason}</p>}
      <p>
        Use an image you have permission to process. Files stay local. Delete
        them here or let the app clean up after 24 hours.
      </p>
      {health?.error && (
        <p role="alert">
          Check the local encoder cache and available memory, then restart the
          server.
        </p>
      )}
      {initialKey ? (
        <p role="status">Restoring workspace…</p>
      ) : !asset ? (
        <label className="upload">
          Choose a local image
          <input
            type="file"
            accept="image/jpeg,image/png,image/webp"
            disabled={busy}
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = "";
              if (file)
                run(async () => {
                  const form = new FormData();
                  form.append("file", file);
                  save({ asset: await api<Asset>("assets", "POST", form) });
                });
            }}
          />
          <span>PNG, JPEG or WebP · 10 MiB / 16 MP maximum</span>
        </label>
      ) : (
        <>
          <p>
            Source {asset.source_width} × {asset.source_height} → Working image{" "}
            {asset.width} × {asset.height} px. The download uses the working
            size.
          </p>
          <section>
            {previous?.result && previous.job_id !== job?.job_id && job && (
              <figure>
                <img
                  alt="Previous method"
                  src={"/api/artifacts/" + previous.job_id}
                  onError={() => setPrevious(undefined)}
                />
                <figcaption>
                  {previous.result.checkpoint_id ??
                    (previous.result.method === "compression_aware"
                      ? "V2"
                      : "V1")}{" "}
                  · {previous.result.preset.name} ·{" "}
                  {previous.result.elapsed_seconds.toFixed(2)} s · SSIM{" "}
                  {previous.result.ssim?.toFixed(4) ?? "N/A"}
                </figcaption>
              </figure>
            )}
            <figure>
              <img
                alt="Canonical original"
                src={"/api/artifacts/" + asset.asset_id}
              />
              <figcaption>Original · RGB</figcaption>
            </figure>
            {result && job && (
              <figure>
                <img
                  alt="Protected result"
                  src={"/api/artifacts/" + job.job_id}
                />
                <figcaption>
                  Protected ·{" "}
                  {result.checkpoint_id ??
                    (result.method === "compression_aware" ? "V2" : "V1")}{" "}
                  · {result.preset.name}
                </figcaption>
              </figure>
            )}
            {result && job && (
              <figure>
                <img
                  alt="Amplified difference"
                  src={"/api/artifacts/" + job.job_id + "?view=difference"}
                />
                <figcaption>Max channel difference × 30</figcaption>
              </figure>
            )}
          </section>
          <div className="actions">
            {(!job || result) && (
              <>
                <label>
                  {learned?.ready || v2?.ready || method !== "conventional" ? (
                    <select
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
                        Learned
                      </option>
                    </select>
                  ) : (
                    "Conventional V1"
                  )}{" "}
                  <select
                    value={preset}
                    onChange={(e) => setPreset(e.target.value)}
                  >
                    {(method !== "conventional"
                      ? (selected?.presets ?? [])
                      : presets
                    ).map((p) => (
                      <option key={p}>{p}</option>
                    ))}
                  </select>
                </label>
                <button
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
              </>
            )}
            {result && job && (
              <a
                href={"/api/artifacts/" + job.job_id}
                download="cloakguard.png"
              >
                Download PNG
              </a>
            )}
            <button
              className="delete"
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
              Delete files
            </button>
          </div>
          {job && (
            <p role="status">
              {job.stage || job.state}{" "}
              {active && !!job.total && job.completed + " / " + job.total}
              {job.error &&
                " · " +
                  job.error.code +
                  " · Delete files and retry with a different image or preset."}
            </p>
          )}
          {result && (
            <article>
              <b>
                PSNR {result.psnr_db.toFixed(2)} dB · SSIM{" "}
                {result.ssim?.toFixed(4) ?? "unavailable"} · Max change{" "}
                {result.max_pixel_change}/255
              </b>
              <p>
                Mean absolute change {result.mean_pixel_change.toFixed(2)}/255 ·
                RMS{" "}
                {result.rms == null
                  ? "unavailable"
                  : result.rms.toFixed(2) + "/255"}
              </p>
              {(result.psnr_db < 35 ||
                (result.ssim != null && result.ssim < 0.95)) && (
                <p>
                  Review the preview.{" "}
                  {result.psnr_db < 35 && "PSNR below 35 dB. "}
                  {result.ssim != null &&
                    result.ssim < 0.95 &&
                    "SSIM below 0.95."}
                </p>
              )}
              <p>
                {result.elapsed_seconds.toFixed(2)} s · Revision{" "}
                {result.model_revision}
              </p>
            </article>
          )}
        </>
      )}
      {job && result && <CompressionLab key={job.job_id} id={job.job_id} />}
      {message && <p role="alert">{message}</p>}
      <Research model={learned} />
      <footer>
        Images are resized to fit 256 × 256 pixels. Quality scores measure
        visual similarity. Protection against editing is unproven. Avoid
        sensitive images.
      </footer>
    </main>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
