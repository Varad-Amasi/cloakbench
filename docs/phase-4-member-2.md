# Phase 4 · Compression Lab

Run the [local application](phase-1-2.md), complete a conventional V1 job, then choose **Run Compression Lab**. The server reads the saved RGB pair at the app's working size. No editor runs and the server stores no additional user files. Download JSON includes settings and both comparisons. The report expires with the job. The read-only `GET /api/capabilities` endpoint lists V1 readiness and the unavailable V2 adapter. Requests for V2 are rejected.

**Remaining difference** compares transformed clean with transformed protected. **Transform loss** compares the protected PNG with its transformed copy. Both use the same channel scale from 0 to 255. Identical pairs have infinite PSNR, recorded as null with an explicit identical flag. SSIM is unavailable below seven pixels on either axis. LPIPS runs only in the offline report.

## Development results

Use the preview selector to inspect T0 through T4. Switching comparisons changes the reference image. Each preview comes from the saved pair using the same codec settings as the measurements. A failed measurement can be retried. If browser storage is blocked, keep the tab open until you have downloaded the result and deleted your files.

New offline reports include `manifest.json` with all five transform settings and `report.html` with expandable method tables. Open the HTML file locally. The writer publishes the directory only after every export succeeds. A failed write can be retried with the same name. Earlier reports remain unchanged.

Run `python -m evaluation.phase4 --run p3-shapes` once after the [Phase 3 pilot](phase-3-member-2.md). The command verifies the pilot and reads its frozen T0 inputs. Use a separate pilot name for a new experiment. Under `runtime/phase4/p3-shapes/`, each method CSV contains 20 observations. The 60 records in `measurements.json` include source IDs, hashes, geometry and codec settings. `summary.json` groups results by condition and method.

Each entry below is the mean of four 512 × 512 synthetic shapes. RMS values use channel levels. SSIM and AlexNet LPIPS compare equally transformed clean and V1 images.

| Condition | Clean loss RMS | Noise remaining RMS | Noise loss RMS | V1 remaining RMS | V1 loss RMS | V1 SSIM | V1 LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| T0 PNG | 0 | 2.5816 | 0 | 3.2113 | 0 | 0.8805 | 0.2351 |
| T1 JPEG 75 | 4.6594 | 1.8896 | 5.4997 | 2.9974 | 5.5244 | 0.9156 | 0.1799 |
| T2 Resize | 4.7909 | 1.2077 | 5.4224 | 1.8283 | 5.4333 | 0.9578 | 0.1202 |
| T3 JPEG 50 | 5.3220 | 1.9577 | 5.9279 | 2.7500 | 6.0338 | 0.9378 | 0.1714 |
| T4 Resize + JPEG 75 | 5.4539 | 1.3158 | 6.1308 | 2.0534 | 6.1662 | 0.9533 | 0.1223 |

Resize uses Lanczos to half size rounded down with a one-pixel minimum, then restores the original geometry. JPEG uses 4:2:0 sampling with progressive encoding and optimization disabled. The original four-level bound applies before transforms. JPEG 75 produced a peak paired V1 difference of 51.

No teacher selected. V1 missed the mean LPIPS target of 0.05 in every condition. These observations cannot establish prevention, platform-specific behavior or V2 quality. The joint gate still needs Member 1's independent V2 adapter, matched editing evidence and the team's candidate decision.
