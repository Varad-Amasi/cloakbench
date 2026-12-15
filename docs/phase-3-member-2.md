# Phase 3 · Member 2

The local application uses the existing conventional V1 contract and one SQLite job worker. It reopens the saved PNG before publishing results. The result page now includes RMS, mean absolute channel change and visual quality warnings. See [the application setup](phase-1-2.md) to run it.

The benchmark is a separate local command. It accepts only the [development manifest](../configs/phase3.json) and the existing baseline files. It cannot send an uploaded user image to an editor. It uses neither the held-out editor nor the locked test split.

## Local verification on 15 December 2026

The primary editor attempted all 24 planned trials. Its safety checker rejected three outputs. The ledger retains those rows as `no_output` with reason `safety_rejected`. The 21 generated PNGs formed five complete groups out of eight. The review archive was checked against the ledger hashes. A second run left all 24 attempts and the ledger hash unchanged. No human ratings were entered. Edit success, prevention and retention remain unavailable until review.

| Condition | Input | Mean PSNR (dB) | Mean SSIM | Mean LPIPS | Mean RMS | Peak change |
|---|---|---:|---:|---:|---:|---:|
| Pristine | Noise | 39.8931 | 0.9160 | 0.0858 | 2.5816 | 4 |
| Pristine | V1 | 38.0008 | 0.8805 | 0.2351 | 3.2113 | 4 |
| JPEG 75 | Noise | 43.4780 | 0.9721 | 0.0392 | 1.8896 | 34 |
| JPEG 75 | V1 | 38.9888 | 0.9156 | 0.1799 | 2.9974 | 51 |

Each row summarizes four paired inputs, including inputs whose subsequent edits were rejected. The two methods had the same original peak budget but different RMS distortion. V1 missed the mean SSIM and LPIPS goals under both conditions. JPEG can increase the peak residual even when the average falls.

The CUDA editing session with prepared inputs took 110.01 seconds on an RTX 4050 Laptop GPU and peaked at 2,844 MiB reserved. The frozen configuration digest was `b34ff65dfc07c5492e2e7dac94b106f1c21bcf303b6153dc995ca6a6851970c9`. The run used the existing baseline scripts unchanged. The automated suite passed 70 unit tests and three browser checks.

## Regression checks

The subsequent review passed 75 unit tests and three browser checks. Re-exporting a copy of the original pilot preserved the numeric results and produced an identical review archive. The original run remains available for rating and export. It predates the separate checksum for prepared measurements.

Regenerating the fixtures with seed 42 reproduced the clean and noise PNGs exactly. The four regenerated V1 images differed from their earlier versions by up to eight channel levels between runs. Each version stayed within four levels of clean. Preserve the original inputs for comparisons. A seed alone does not guarantee identical V1 pixels.

## Reproduce the pilot

Run from the repository root in the Python 3.12 V1 environment with CUDA. Stop the application before the pilot. Both processes use the same local worker lock. The first model setup needs network access and permission to use the pinned model assets. For a new machine, run `python -m ml.editor_smoke` in that environment once to cache the primary editor. The benchmark loads the editor from the local cache only. AlexNet LPIPS may download weights on first use.

```powershell
$python = ".venv\Scripts\python.exe"
& $python -m evaluation plan
& $python -m ml.generate_dev_dataset
& $python -m ml.prepare_dev_baselines
& $python -m evaluation prepare --run p3-repeat
& $python -m evaluation run --run p3-repeat
& $python -m evaluation export --run p3-repeat
```

The two `ml` commands are existing Member 1 entry points. They write four procedural shapes and three saved inputs per scene under `runtime/development` and `runtime/dev_baselines`. Generate them once. A resumed run uses its own frozen inputs. Preparation is optional because `run` also prepares a new folder. `plan` loads no model. `export` needs neither CUDA nor editor weights.

For a short pass use `run --run p3-repeat --limit 3` to attempt one complete group on a new run. Repeat without the limit to resume. A new run name must begin with `p3-`. Use a new name when changing the experiment or code. Keep the original evidence intact.

New runs require the updated baseline generator. It records each candidate's decoded RGB hash, preset and encoder configuration in `metrics.json`. The runner checks these records against the saved images. The plan digest describes the proposed experiment. The frozen run digest also includes the actual candidate hashes and determines the final trial IDs.

## What is matched

- The four 512 × 512 images are programmatically generated non-person shapes from `ml.generate_dev_dataset`, seeded with 42. The allowlist pins each decoded RGB hash including its dimensions. No third-party photographs, user files or training data are included.
- C1 is clean, C2 is seeded random noise and C3 is the standard conventional cloak. The two modified PNGs must differ from clean and respect the same 4/255 maximum channel change. This is a shared upper bound. Actual distortion can differ substantially.
- The existing development baseline generator uses native 512 × 512 inputs. The editor receives that same geometry in every arm. The browser retains its separate 256-pixel maximum long edge. This pilot does not measure editor response to browser downloads.
- T0 uses lossless PNG. T1 encodes and decodes JPEG at quality 75 with 4:2:0 chroma subsampling, non-progressive and without optimization. The reusable module also supports T2, a Lanczos half-size round trip with floor rounding and minimum one pixel, T3 JPEG quality 50, and T4 T2 followed by T1. Only T0 and T1 are in the pilot.
- Each group uses the same source, transform, prompt, mask, pinned primary editor, seed 42, 20 steps and guidance 7.5. The fixed rectangle and prompt follow the existing development script. The safety checker must load. The runner saves only a single explicitly cleared output of the expected mode and size.
- Four images × two conditions × three methods produce 24 trials in eight groups. The runner serializes editor calls, records an attempt before inference and saves one logical row per trial. Only pending, interrupted or infrastructure-failed work can be retried. Safety rejection, missing clearance and unjudgeable responses are recorded separately. Reopening a run verifies saved input and output hashes. Timing in `attempts.csv` separates the synchronized editor call from the full attempt including image I/O. Session JSON records loading, overall runtime and peak GPU memory.

## Review and export

The original pilot is in `runtime/phase3/p3-shapes/`. The rating commands below target that pilot by default. For the new run, append `--run p3-repeat` to each command and use its own sheets. Keep generated images, models and individual ratings outside Git. Give each reviewer a separate local copy of **review.zip**. It contains randomized, metadata-stripped PNGs, a blank CSV and the [rubric](phase3-rubric.md). ZIP timestamps are normalized to conceal generation order. The ledger and unblinded exports must stay separate. Complete independent reviews before comparing notes.

```powershell
& $python -m evaluation rate member1 runtime/member1.csv
& $python -m evaluation rate member2 runtime/member2.csv
& $python -m evaluation rate resolution runtime/resolution.csv
```

Use the resolution command only for disagreements. Until both reviewers submit ratings, or while an outcome disagrees, the assessment stays unknown. Reimporting an identical rating is safe. Conflicting replacements are rejected. A blank row is skipped. Reviewer IDs identify roles on a trusted local machine and do not authenticate people.

| File | Meaning |
|---|---|
| `run_manifest.json` | Planned IDs, fixture hashes, code and rubric digests, model revisions, numeric settings and library versions |
| `ledger.json` | Saved inputs, actual outputs, hashes and attempts. Ratings are kept separately in `ratings.json` |
| `trials.csv` and `attempts.csv` | One row per planned observation and one per attempt, respectively |
| `quality.csv` | Residual and transform-only fidelity for each observation |
| `assessments.csv` | Two independent ratings, quality notes, disagreement, resolution and final outcome |
| `summary.json` and `results.md` | Coverage, matched results and visual quality. JSON also includes paired differences, retention and sensitivity bounds |

Residual compares the transformed clean image with the equally transformed candidate. Degradation compares the candidate with its own transformed copy. RGB metrics use range 255. Signed differences precede absolute value and squaring. SSIM uses a seven-pixel window per channel and is unavailable for smaller sides. LPIPS uses AlexNet with RGB in [-1, 1]. Identical inputs have infinite PSNR in Python, represented by a null or blank and an explicit identical flag in exports. PSNR means use only finite values.

Eligible groups require a known successful clean edit and a known candidate outcome. PSR counts candidate failures in those groups. Coverage divides eligible by planned groups within the condition. Wilson intervals describe sampling uncertainty on that small denominator. Sensitivity bounds assign all unknown candidates under successful clean edits first to success and then to failure. V1 minus noise and JPEG retention use shared eligible IDs only. A missing denominator or zero pristine PSR gives an unavailable ratio. Independent review and team agreement are required before interpreting a training direction.
