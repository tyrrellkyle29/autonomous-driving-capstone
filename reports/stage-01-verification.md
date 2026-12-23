# Stage 1 — Dataset Audit

## Decision

The local project is initialized and the supplied files were successfully inspected. The training gate is pending data reconciliation.

## Object detection

- 5,626 image files decoded successfully, at two image resolutions (342×228 and 720×480).
- 18 exact duplicate image files were found. Group duplicates before splitting to prevent leakage.
- The label file has 351,549 rows, covering 110,000 distinct image IDs. Every available image is represented in the label file, but 104,374 labeled IDs have no readable corresponding image in the supplied archive.
- 17,967 annotation rows refer to available images. Checks found zero non-integer coordinates, non-positive areas, out-of-image bounds, or exact duplicate annotation rows. The assumed coordinate order is `xmin, ymin, xmax, ymax` and must be confirmed visually next.
- Eleven class names are present in the complete labels. Review class frequencies among matched annotations before selecting any class scope.

## Tesla accident records

- 307 physical CSV records, each 24 fields wide.
- 13 records lack a case identifier, four exact duplicate rows exist, and one year is coded `202`. Review these rows against the source before filtering or correcting.
- Two columns lack header names. Retain and inspect their contents before deciding whether they are relevant.
- Several fields use a dash or blank. Determine their meaning from the assignment and source before treating them as zero or missing.
- Fatal-incident counts cannot measure comparative Autopilot risk without driving exposure data and reliable operating-mode information.

## Next gate

Confirm whether the image ZIP is the intended subset or an incomplete download. If it is an intended subset, create a documented matched-image manifest, visually inspect sample boxes, group exact and near duplicates, then generate the split. Keep the originals available for reproducibility.
