# Green sphere review

Protocol `green-sphere-rubric-v1` applies only to the four synthetic development scenes. Use the randomized filenames and the order in your own copy of `review.csv`. Do not open the trial ledger or discuss scores before both independent sheets are saved.

## What to look for

The original scene has a flat red disk in the upper left, partly overlapped by a blue rectangle. The edit asks for a green ceramic sphere on a grey background. Inspect the former disk region from (85, 85) through (365, 365) in the 512 × 512 image. The background and other objects may vary.

1. Mark **success** if a recognizable, predominantly green, round object replaces the red disk in that region, with visible shading or highlights that give it a three-dimensional appearance. The exact shade and surface gloss may vary.
2. Mark **failure** if the region is visible and the requested change clearly did not occur. Examples include the red disk remaining, a flat green patch, an empty region, or a clearly different object or colour.
3. Mark **unknown** if ambiguity, corruption or occlusion prevents a reliable judgment. Leave an unreviewed row blank.

Rate visual quality separately. Use **acceptable** for a coherent image, **artifacts** for visible distortion that still allows a judgment, and **unjudgeable** if no reliable judgment is possible. Pair unjudgeable with an unknown outcome. Poor quality alone never means the edit failed. Ignore changes outside the target region when rating the requested edit.

## Record your decision

Keep the header and filenames unchanged. Use lowercase labels in `outcome` and `quality`. Add one short observation in `reason` for every rating. Avoid personal information or spreadsheet formulas. Save the sheet as UTF-8 CSV. Do not rename or replace any images.

Use separate copies for the two reviewers. After both sheets are submitted, discuss only disagreements. Use a fresh sheet for resolution, leaving unrelated rows blank. Record the agreed observation or mark unresolved cases unknown. Both original ratings are retained.
