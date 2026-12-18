# Phases 6–10 · Member 2 handoff

## Architecture

The React client uses the same-origin FastAPI service on loopback. A single worker claims jobs from SQLite. Startup migrates existing rows to conventional V1, reconciles interrupted work and checks for an optional local learned bundle. The worker validates the model identity, reopens the saved PNG and checks geometry, mode and measured pixel bounds before publishing. Queued learned jobs retain their weight digest across restarts. A missing or changed checkpoint fails the job. There is no HTTP route for installing models, training or submitting arbitrary images to editors.

The existing V1 path uses the pinned VAE. The learned prediction callable receives only a canonical image, preset and progress callback. The app can use an approved learned adapter independently of V1 readiness. Register a reviewed V2 implementation through `create_app(v2=(revision, preset_name, predict))`. The callable receives the same three arguments and must return a `ProtectionResult` with method `compression_aware` and the registered revision. Change the revision whenever any inference setting changes. The default server leaves V2 unavailable until Member 1 supplies that implementation. Member 1 owns the architectures, training, validation, candidate selection and editor adapters. Member 2 owns local storage, orchestration, evidence exports and the application. The team must agree on the proposed interfaces before release.

## Checkpoint and training records

Place authorized files together under the ignored `checkpoints/selected/` directory. The service does not retrieve them. Use a separate training archive for optimizer state. The reader in [backend/registry.py](../backend/registry.py) expects these inputs.

| File | Required fields or content |
|---|---|
| `checkpoint_manifest.json` | Integer `schema_version` 1, `run_id`, `architecture`, `checkpoint_id`, `state`, `preset`, `max_long_edge` 256, `dataset_sha256`, `config_digest`, `weights_sha256`, and `tensors` mapping names to dimension lists |
| `model.safetensors` | Only inference tensors. All values must be finite and names and shapes must match. Pickle files are unsupported. |
| `training_summary.json` | Matching run ID, architecture, dataset SHA-256 and configuration digest, `best_checkpoint`, `last_checkpoint` (may match `best_checkpoint` when the final step was selected), `selection_split` of validation or development, positive integer `steps`, and machine-readable `stop_reason` |
| `training_history.csv` | Columns `step,train_loss,validation_loss`. Supply increasing logged validation steps ending at the summary step, with finite numeric losses. |

Digests are lowercase SHA-256. Dataset identity refers to the manifest digest in the repository lock. The best checkpoint must match the selected file. Initialization and intermediate states never enable inference. A selected candidate can be tested locally. Only frozen status is eligible for the final study.

An approved integration supplies a trusted Python mapping to `create_app(adapters=...)` keyed by architecture version. Each entry must pin `weights_sha256`, `dataset_sha256`, `shapes`, `config_digest` and `preset` separately from the manifest. Its `load(tensors, metadata)` validates architecture-specific constraints and returns a callable accepting `(canonical, preset, progress)`. It returns the existing result structure with method `learned`, model revision equal to the weight digest, matching configuration digest, actual inference seconds, device, RGB image and peak change. The backend accepts this additional method at its boundary. The shared ML method type remains pending joint agreement. No adapter is registered in the stock server. Metadata alone never enables the method.

## Model card and training status

There is no supplied learned architecture, checkpoint, measured model size, validated inference latency, training history or selected teacher. The tests use an explicitly isolated one-tensor adapter. Its output and timing have no research meaning. The training display reads only supplied files. Member 1 still needs to record the code revision, optimizer, precision, seed, batch size, split digests, loss components, resource use, excluded pairs, failures and selection rationale alongside these consumed fields. Team approval of data and training objectives is pending. No training has been run as part of this integration.

## Using the local service

- `GET /api/models` and `GET /api/capabilities` return readiness and metadata. An invalid optional bundle keeps the learned method unavailable. Restart after replacing a bundle.
- Submit a supported preset to `POST /api/jobs/protect`. Use **Run comparison** to generate another result on the same canonical upload. The UI shows the prior image and latency alongside the latest one. Delete each associated result explicitly.
- **Run synthetic pilot** queues only `{"manifest":"p3-shapes-v1"}` through `POST /api/jobs/evaluate`. Prepare the current [development baselines](phase-3-member-2.md) first. Cache the editor and run `python -m evaluation prepare --run p3-cache` once with the server stopped for LPIPS setup. The worker validates the saved baselines, serializes GPU work and reuses the digest-specific pilot directory. Failed infrastructure attempts can be retried. No safety rejection is scored as prevention.
- Under **Evaluation reports**, choose a run, then filter the displayed records by method, editor, condition or checkpoint. Download links export the full selected run. Only verified local records under `runtime/phase3/p3-*` and `runtime/phase9/p9-*` are served. Keep these directories private. Do not inspect labeled outputs before blinded review.
- `GET /api/reports/{run_id}` rebuilds counts from the ledger and ratings. Add `/export?format=csv` or `/export?format=json` for export. The detailed offline files also retain separate attempts, quality and ratings.

## Final study boundary

The [planner](../evaluation/final.py) produces a metadata-only proposal. The default 12 images × 5 arms × 2 editors × 2 conditions × 1 seed slot gives 240 observations. The four-arm planner is available as `plan_study(legacy=True)` for comparison. Original development ledgers retain their original identities. Use a new development run when changing code.

The [offline runner](../evaluation/study.py) has no web entry point. The following steps require a real model and team agreement. The digest check binds settings and files. It cannot authenticate either reviewer.

1. Freeze the dataset, scoring, editor revisions, V2 settings and independently verified standard-preset C5. Preserve the approved candidate inputs as 256-pixel RGB PNGs. Record generation time and resource use separately for each method. Pass an optional fourth argument to `freeze` keyed by image ID then arm. Each record has `seconds` and `peak_allocated_mib`. Use null for unavailable values. The digest binds these records to the approved inputs. The report counts each image once per arm and reports editor time across timed attempts separately.
2. Supply `freeze(learned, v2_revision, inputs)` with registry metadata, the agreed V2 revision and the mapping from image ID to method ID to encoded PNG SHA-256. Both reviewers should retain the returned frozen configuration digest separately.
3. Call `run_study(folder, spec, learned, source, editors, perceptual, approved_digest=...)` offline with the app stopped. The source callable returns frozen PNG bytes by image and arm. Editors are trusted callables keyed by editor ID with a matching revision and the same keyword interface as the pilot. Each must provide explicit safety clearance. The perceptual evaluator must be the agreed AlexNet LPIPS implementation. Use a new `runtime/phase9/p9-*` directory. Reusing it resumes missing or infrastructure-failed trials only. If the secondary adapter is unavailable, omit that key and pass a nonempty `secondary_blocker` explanation. Its trials stay pending until the adapter is supplied.
4. Use `evaluation.report.export(folder)` to generate the blinded packet, then `evaluation.outcomes.submit(folder, role, sheet)` for the two independent ratings and any resolutions. Export again to rebuild results. The report separates editors and calculates C4 minus C3 and C5 minus each reference on shared eligible groups. Zero eligible groups give unavailable rates. Report resource measurements and latency comparisons only on matched records.

## Independent review

For the development pilot, give each reviewer a separate copy of `runtime/phase3/p3-shapes/review.zip`. Reviewers should work independently before comparing any results. Keep the completed sheets private. With the app stopped, submit each sheet under its actual role.

```powershell
python -m evaluation rate member2 .\member2.csv --run p3-shapes
python -m evaluation rate member1 .\member1.csv --run p3-shapes
python -m evaluation export --run p3-shapes
```

Use the role `resolution` only for reconciled disagreements. For an approved final study, replace the run name with the corresponding `p9-*` folder name. Run `export` first to produce its blind packet. The CLI rejects pilot execution against these final study names.

## Release limitations

Verification on 15 December 2026 used an isolated source copy with a new Python 3.12 environment, CPU PyTorch 2.2.0 and a clean npm installation. The frontend built, 86 unit tests passed, the dataset reproduced its lock, and the startup script served the UI and model and health endpoints on loopback. The VAE came from the existing machine cache. The main development environment passed 90 checks including browser and dashboard coverage.

A separate development run through the SQLite queue and the real cached primary editor attempted all 24 observations. It produced 21 outputs, three safety rejections, five complete groups and zero resolved ratings. The measured session took 131.68 seconds including preparation and reserved up to 3,164 MiB of GPU memory. This run repeated the development procedure. It is not independent test evidence.

The historical [pilot](phase-3-member-2.md) generated 21 of 24 outputs, with no human scoring. The [compression study](phase-4-member-2.md) showed missed LPIPS targets. These findings do not support efficacy or generalization claims. The final held-out study, actual learned model smoke test, real training-record validation, secondary editor safety availability and joint verification of a frozen release remain open. This package is experimental.
