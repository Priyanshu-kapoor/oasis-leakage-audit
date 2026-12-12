# Data audit

Raw root: `data/raw/Data`. Every image filename parsed (parser raises otherwise).

## Images, subjects, scans per class

| class | images | subjects | scans | sessions |
|---|---|---|---|---|
| Non Demented | 67222 | 266 | 1102 | ['MR1', 'MR2'] |
| Very mild Dementia | 13725 | 58 | 225 | ['MR1'] |
| Mild Dementia | 5002 | 21 | 82 | ['MR1'] |
| Moderate Dementia | 488 | 2 | 8 | ['MR1'] |
| total | 86437 | 347 | 1417 | ['MR1', 'MR2'] |

Subjects with more than one class label: **0**

## Scans per subject

| scans | subjects |
|---|---|
| 2 | 2 |
| 3 | 45 |
| 4 | 280 |
| 6 | 1 |
| 8 | 19 |

## Sessions per subject

| sessions | subjects |
|---|---|
| 1 | 328 |
| 2 | 19 |

mpr numbers present: [1, 2, 3, 4, 5, 6]

Subjects with >1 session (19): OAS1_0061, OAS1_0080, OAS1_0092, OAS1_0101, OAS1_0111, OAS1_0117, OAS1_0145, OAS1_0150, OAS1_0156, OAS1_0191, OAS1_0202, OAS1_0230, OAS1_0236, OAS1_0239, OAS1_0249, OAS1_0285, OAS1_0353, OAS1_0368, OAS1_0379

## Slices

Slice index range overall: 100 .. 160  
Slices per scan: min 61, median 61, max 61  
Per-scan (min,max) slice index combinations: {(100, 160): 1417}  
Scans whose slice indices are not contiguous: 0

## Image size and mode (all files)

Sizes (W,H): {(496, 248): 86437}  
Modes: {'RGB': 86437}

Pixel stats on 500 random images: min 0, max 255, mean 42.1, fraction of zero pixels 0.300; channels identical (if RGB): True

## Demographics join (oasis_cross-sectional.csv, MR1 rows)

Subjects matched: 347 / 347

Folder class agrees with table CDR for 200 / 200 subjects with a CDR value

Non Demented subjects with missing CDR in the table (typically young controls): 147

### Age per class (subjects)

| class | count | min | median | max | n_age_ge_60 |
|---|---|---|---|---|---|
| Non Demented | 266 | 18 | 43.5 | 94 | 85 |
| Very mild Dementia | 58 | 62 | 77.0 | 90 | 58 |
| Mild Dementia | 21 | 65 | 78.0 | 96 | 21 |
| Moderate Dementia | 2 | 78 | 82.0 | 86 | 2 |
