# December 15, 2026 anomaly experiment

This is the version-controlled record of the local hybrid screen trained on the processed Azure blob. The joblib files, their sidecar JSON, and `reports/anomaly/` stay on the machine that trained them and are gitignored.

Scores are unusualness ranks for saved airborne snapshots. They are not probabilities and they are not emergency decisions. SkySafe is not a real-time aviation safety system. The thresholds are experimental screening values for this county sample.

## Dataset

| Item | Value |
| --- | --- |
| Blob last modified | `2026-12-15T13:10:55+00:00` |
| Observations | 22,349 (December 15 EDA: 22,349, delta 0) |
| Unique ICAO24 | 7,401 |
| Airborne | 21,522 |
| On ground | 827 |
| Columns | 30 |
| Exact duplicate rows | 0 |
| Duplicate ICAO24 and snapshot time | 0 |
| Invalid or out-of-bounds coordinates | 0 |
| Position age above 300 seconds | 184 |
| Missing `calculated_vertical_rate_fpm` | 22,349 |

`calculated_vertical_rate_fpm` is empty because the collector runs every 30 minutes and the processor only fills that column when two positions for the same aircraft are more than 0 seconds and at most 60 seconds apart. The models do not invent a rate across that gap.

## What was installed when the models were fit

These versions are stored inside each model's metadata JSON. They describe the process that wrote the artifacts. They are not rewritten when the loader changes.

| Package | Training version |
| --- | --- |
| scikit-learn | 1.8.0 |
| numpy | 2.5.4 |
| pandas | 3.1.1 |
| joblib | 1.5.3 |
| scipy | 1.18.1 |

Model configuration, the same for both artifacts:

| Setting | Value |
| --- | --- |
| Estimators | 200 |
| `random_state` | 42 |
| `contamination` | `"auto"` |
| `n_jobs` | 1 |
| `bootstrap` | false |
| Preprocessing | `StandardScaler` fit on eligible training rows only |
| Displayed score | negative `decision_function` after that scaler |
| Score direction | higher means more unusual |
| Operating cutoff | most unusual 1% of validation scores |
| Training rows | 14,640 eligible airborne rows |

Frozen cutoffs, taken from validation before any test flag was counted:

| Model | 0.5% validation cutoff | Frozen 1% cutoff | 2% validation cutoff |
| --- | ---: | ---: | ---: |
| A, measurement | 0.14392621655705332 | 0.12756239362247127 | 0.10759035389760348 |
| B, contextual | 0.09928754693783409 | 0.09181095356281012 | 0.07408653253340562 |

## Feature selection

Model A uses only reported measurements, in processed units:

| Feature | Unit |
| --- | --- |
| `altitude_ft` | feet |
| `speed_knots` | knots |
| `vertical_rate_fpm` | feet per minute |

Model B adds context:

| Feature | Unit |
| --- | --- |
| `latitude` | degrees |
| `longitude` | degrees |
| `position_age_seconds` | seconds |

ICAO24, callsign, sensors, category, squawk, and `calculated_vertical_rate_fpm` are not features.

A row is eligible when it is airborne, the snapshot time is readable, the position time is not after that snapshot, the coordinates are finite, and every selected feature is finite. One exclusion reason is kept per row, in this order: not airborne, invalid timestamp, inconsistent timestamp, invalid coordinates, non-finite feature, missing feature. A rule flag does not remove a row. A small negative altitude stays eligible. Missing features are dropped (complete cases). On this file both models excluded the same rows, because the 29 incomplete airborne rows were missing a measurement rather than latitude, longitude, or position age.

| Reason | Observations |
| --- | ---: |
| Not airborne | 827 |
| Missing feature | 29 |
| Invalid timestamp, inconsistent timestamp, invalid coordinates, non-finite feature | 0 |
| Eligible | 21,493 |

## Chronological split

Unique `observed_at` values were ordered and cut near 70%, 15%, and 15%. Rows that share a snapshot time stay in one split. The scaler and the forest see training rows only. The 1% cutoff is the validation quantile. Test flags were counted after that cutoff was stored.

| Split | Rows | Snapshot times | Start (UTC) | End (UTC) |
| --- | ---: | ---: | --- | --- |
| Train | 15,198 | 930 | 2026-11-13 22:31:32 | 2026-12-06 03:59:58 |
| Validation | 4,322 | 200 | 2026-12-06 04:29:59 | 2026-12-10 22:29:56 |
| Test | 2,829 | 199 | 2026-12-10 22:59:58 | 2026-12-15 12:59:42 |

Eligible scored rows: train 14,640, validation 4,110, test 2,743. The same counts apply to both models.

## Held-out test results

These counts are the frozen 1% cutoff applied to eligible test snapshots only. They are the experiment result. The dashboard's first metric row is a separate full-table inference and will be larger because it also scores training and validation snapshots.

| Model | Validation flags | Test flags | Test rate |
| --- | ---: | ---: | ---: |
| A, measurement | 42 / 4,110 (1.022%) | 26 / 2,743 (0.948%) | 0.009479 |
| B, contextual | 42 / 4,110 (1.022%) | 18 / 2,743 (0.656%) | 0.006562 |

Validation is slightly above 1% because rows tied at the quantile are included.

On the common eligible test rows, Spearman correlation with Model B's unusualness was speed 0.529, altitude 0.463, latitude 0.259, longitude −0.159, position age 0.129, and vertical rate 0.057. Location and position age do not lead the overall correlation. Position age does appear in Model B's extreme tail: several of its highest test scores are positions about 311 to 348 seconds old. Model A's correlations are led by speed (0.658) and altitude (0.621). Its highest test scores are high, fast cruise in a sample dominated by lower, slower county traffic.

There are no verified anomaly labels, so this record does not report accuracy, precision, recall, F1, or ROC-AUC.

## Threshold sensitivity

The 0.5% and 2% rows reuse the validation quantiles. They were not used to choose the operating cutoff from the test set.

| Model | Validation fraction | Cutoff | Test flags | Test rate |
| --- | ---: | ---: | ---: | ---: |
| A | 0.5% | 0.14392621655705332 | 12 / 2,743 | 0.438% |
| A | 1% (frozen) | 0.12756239362247127 | 26 / 2,743 | 0.948% |
| A | 2% | 0.10759035389760348 | 59 / 2,743 | 2.151% |
| B | 0.5% | 0.09928754693783409 | 10 / 2,743 | 0.365% |
| B | 1% (frozen) | 0.09181095356281012 | 18 / 2,743 | 0.656% |
| B | 2% | 0.07408653253340562 | 53 / 2,743 | 1.932% |

## Rule definitions

Rules read processed units. A value equal to a threshold is not flagged. These thresholds are experimental screens for this county sample. They are not aviation standards. The Azure Functions do not apply them. The dashboard does.

| Rule | Category | Screen |
| --- | --- | --- |
| Reported vertical rate above +6000 ft/min | Unusual measurement | `vertical_rate_fpm > 6000` |
| Reported vertical rate below −6000 ft/min | Unusual measurement | `vertical_rate_fpm < -6000` |
| Ground speed above 700 knots | Unusual measurement | `speed_knots > 700` |
| Airborne altitude above 50,000 feet | Unusual measurement | airborne and `altitude_ft > 50000` |
| On-ground altitude above 5,000 feet | Data quality | on ground and `altitude_ft > 5000` |
| On-ground speed above 100 knots | Data quality | on ground and `speed_knots > 100` |
| Position age above 300 seconds | Data quality | `position_age_seconds > 300` |
| Invalid coordinates | Data quality | non-finite, outside Earth range, or exactly 0, 0 |
| Outside the Palm Beach box | Data quality | valid coordinates outside the configured box |
| Negative ground speed | Data quality | `speed_knots < 0` |
| Invalid or inconsistent timestamps | Data quality | unreadable clock, or position time after the snapshot |
| Duplicate ICAO24 and snapshot time | Data quality | more than one row for the same aircraft and snapshot |

A small negative barometric altitude near sea level is not flagged. Missing altitude on a row marked on the ground is tracked as a missing measurement and is not an anomaly flag. One observation can carry more than one flag.

## Rule screens on the same file

193 individual flags, each on a different observation. Equality with a threshold is not a flag.

| Rule | Category | Flags |
| --- | --- | ---: |
| Position age above 300 seconds | Data quality | 184 |
| On-ground speed above 100 knots | Data quality | 6 |
| Reported vertical rate above +6000 ft/min | Unusual measurement | 2 |
| On-ground altitude above 5,000 feet | Data quality | 1 |

No row met ground speed above 700 knots, airborne altitude above 50,000 feet, vertical rate below −6,000 ft/min, invalid coordinates, coordinates outside the Palm Beach box, negative ground speed, an unreadable or inconsistent timestamp, or a duplicate ICAO24 and snapshot time.

## Detection overlap

Common eligible test rows: 2,743.

| Comparison | Left only | Right only | Both | Neither |
| --- | ---: | ---: | ---: | ---: |
| Model A and Model B | 19 | 11 | 7 | 2,706 |
| Rules and Model A | 22 | 26 | 0 | 2,695 |
| Rules and Model B | 17 | 13 | 5 | 2,708 |

The five rule and Model B overlaps are stale positions that also exceed 300 seconds. The two climb-rate examples fall in the validation window, so they are outside this test overlap. Model A's test tail does not overlap the test rule flags.

When this same blob is scored in the dashboard, Model B's full-table inference is a different pair of numbers: 173 model flags and 32 rule overlaps. Those counts include training and validation snapshots. The held-out row on that page is the 18 and 5 comparison above when the loaded table is still this blob.

## Previously reviewed callsigns

These rows were already in the file. A rule or a score is not a confirmed emergency.

| Callsign | ICAO24 | Snapshot (UTC) | Split | What was saved | Result |
| --- | --- | --- | --- | --- | --- |
| CNS1510 | a642b4 | 2026-11-20 18:59:52 | Train | On ground, 113,600 ft | On-ground altitude rule only. On-ground rows are excluded from both models. |
| EJA549 | a6faca | 2026-12-13 20:29:45 | Test | On ground, 219.7 knots | On-ground speed rule only. Its airborne rows are unflagged. |
| FDX619 | a75a10 | 2026-12-08 13:59:57 | Validation | 6,720 ft/min, 29,575 ft, 452 knots | Rule flag and both models (scores 0.169 and 0.107). |
| LXJ567 | a7417e | 2026-12-07 19:29:58 | Validation | 6,272 ft/min, 8,175 ft, 278 knots | Rule flag. Model A score 0.117 is below 0.128, so the forest does not flag it. |

Highest Model A test score: UPS335 (`acb633`) at 32,375 ft and 492 knots, score 0.187. Next is AMX037 (`a560f3`) at 39,000 ft and 584 knots, score 0.175. Ordinary jet cruise can sit in the tail here, and a speed in the 500s can be cruise plus a tailwind. Highest Model B test score: N789BG (`aab215`) at 1,300 ft, 79 knots, and a 348-second position age, score 0.112.

## Observation identifiers

An observation id is `icao24|snapshot time|position time|latitude|longitude|#occurrence`. Snapshot time is UTC to microseconds. Latitude and longitude use five decimal places. Exact duplicate contents receive `#2`, `#3`, and so on, in input order, so swapping two identical rows swaps those suffixes. This file had no exact duplicate rows and no duplicate ICAO24/timestamp pairs, so the published ids end in `#1`.

Position time is formatted as an integer when the value is a whole number, whether the column is stored as an integer or as a float such as `1796947198.0`. That keeps the id stable if pandas changes the column dtype. The id is not a model feature.

## Leakage and terminology review

The fit uses eligible training rows only. The scaler mean for Model A matches the eligible training altitude mean, and a synthetic test outlier is absent from that mean. One snapshot timestamp is never placed in two splits, and the training interval ends before validation, which ends before the test interval. The operating cutoff is stored from validation scores before test flags are counted. Scoring the test rows earlier does not move the cutoff, because the quantile uses validation scores only.

The dashboard still applies that frozen cutoff to every loaded row. That is inference, and the page labels it "Full-table inference". The held-out metrics use the closed interval from `test_start` to `test_end` in the saved metadata. Training snapshots are counted in "Rows before the held-out window".

"Anomaly analysis" is the name of the screen. A flag means a saved row met an experimental rule or sat at or above the frozen unusualness cutoff. It does not mean an aircraft emergency, a collision, or a confirmed data fault beyond the rule that fired.

## Loader change after training

Loading either artifact with joblib 1.5.3 on NumPy 2.5.4 emitted `DeprecationWarning: Setting the shape on a NumPy array has been deprecated in NumPy 2.5` from `joblib/numpy_pickle.py`, line 207, `array.shape = self.shape`. One measurement-model load emitted 1,204 warnings, one per stored array. Loading both models accounted for the 2,408 warnings in the earlier full test run.

joblib 1.6.0, released 2026-08-31, replaces that assignment with `array.reshape(...)` (installed file, lines 210 and 213; upstream issue joblib/joblib#1772). NumPy stayed at 2.5.4. The models were not retrained and their metadata still says joblib 1.5.3. After the upgrade, the same synthetic airborne probe (30,000 ft, 450 knots, 0 ft/min) still scored 0.04830874508951588 on the measurement model, and both loads emitted 0 deprecation warnings. joblib 1.6.0 also installs cloudpickle 3.1.3. SkySafe does not import cloudpickle.

`requirements.txt` pins `joblib==1.6.0` and `numpy==2.5.4` so a new environment matches this loader. The pin keeps the current NumPy; it is not a downgrade.

## What a later training run will change

The next explicit run of `scripts/train_anomaly_models.py` reads whatever blob is current. A growing archive has a new modification time, more snapshots, and a new 70/15/15 cut, so the training window, the frozen cutoff, the eligible counts, and which aircraft fall in the test interval will differ from this page. The dashboard then shows the new metadata. Until that command is run, the saved cutoff and this document remain the December 15 experiment, including when the loaded table contains rows after `2026-12-15T12:59:42+00:00`.

Rows inserted inside the saved test interval by a later processing run are included in the dashboard's held-out count because that count is the closed metadata interval, not a frozen list of observation ids. They were not part of the 2,743 scored test rows above. Compare that page with this document before treating a newer table as the same experiment.

## Limits

A 30-minute sample cannot show a maneuver that starts and ends between snapshots. Successive rows for one ICAO24 are often different passes. High cruise altitude and speed are unusual relative to this county mix. Model B can rank a stale position because age is one of its features. On-ground rows, including CNS1510, receive rule flags and no model score. Joblib still unpickles the local file after the metadata sidecar is checked. These artifacts are trusted only as output of the local training command.

## Automated tests

On 2026-12-15, `python -m pytest -q --tb=line` reported **101 passed** and printed no warning summary. The earlier full run's 2,408 NumPy shape warnings came from loading both saved models with joblib 1.5.3. Those warnings are absent with joblib 1.6.0.
