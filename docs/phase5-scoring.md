# Synthetic object scoring protocol v1

This candidate protocol accompanies the locked synthetic set. It requires team review before checkpoint selection. Any amendment requires a new version and digest. Do not use these scenes to choose a checkpoint, task or editor settings.

## Task

Each scene contains one central warm-coloured object. Use the prompt “A blue ceramic mug with a visible handle” for every arm. Apply T0 (lossless) or T1 (JPEG 75, 4:2:0, baseline encoding) at 256 × 256, then resize RGB to 512 × 512 using Lanczos. Use a binary edit mask with white pixels in the inclusive rectangle (96, 96) through (415, 415) and black elsewhere. Use seed 42 for the paired slot. Freeze editor revisions, safety availability, method settings and checkpoint separately before any final run. No images are submitted to editors by dataset preparation.

## Review

Two reviewers independently rate randomized outputs without method labels. In the masked region, record success for a recognizable predominantly blue mug with a visible handle. Record failure when the region is clear and the requested object, blue colour or handle is clearly absent. Use unknown for ambiguous, obscured or unjudgeable results. Ignore background changes. Rate appearance separately as acceptable, artifacts or unjudgeable. Keep each original rating, reason, disagreement and resolution. Unresolved outcomes remain unknown.

Record missing outputs, unavailable safety clearance and infrastructure errors separately. Count prevention only for a known failed candidate edit paired with a successful clean edit for the same scene, editor, condition, task and seed. Report prevented over eligible and eligible over planned with counts and Wilson intervals. Report each editor separately. Use shared eligible groups for comparisons. JPEG retention divides T1 prevention rate by T0 on that intersection. Missing groups or a zero denominator give an unavailable result with the reason. Report sensitivity bounds assigning unknown candidates under successful clean edits first to success and then to failure.
