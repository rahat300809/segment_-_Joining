# V8 HARD Leakage Audit

- PASS: **31**
- WARN: **3**
- FAIL: **0**

## Verdict
**NO HARD TEST LEAKAGE FOUND** on merged Unified clean split, DRIVE, or CHASE_DB1. WARN items are methodological notes (OOF double-use / naming), not train↔test contamination.

## Full checklist

| Status | Scope | Check | Detail |
|---|---|---|---|
| PASS | merged | meta_exists | n=927 file=metadata_v7_clean.csv |
| PASS | merged | split_counts | {'train': 571, 'test': 262, 'val_cal': 94} |
| PASS | merged | patient_overlap_train_val_cal | 0 shared patient_id |
| PASS | merged | patient_overlap_train_test | 0 shared patient_id |
| PASS | merged | patient_overlap_val_cal_test | 0 shared patient_id |
| PASS | merged | unique_record_id | all 927 unique |
| PASS | merged | image_files_readable | all image paths readable |
| PASS | merged | md5_csv_vs_disk | CSV md5 matches disk |
| PASS | merged | md5_cross_split | no identical bytes across splits |
| PASS | merged | md5_within_split_dups | no within-split content dups |
| WARN | merged | image_id_multi_split | 47 image_id strings appear in >1 split (record_id should disambiguate); same-bytes among sampled=0 |
| PASS | merged | scorer_vs_crc_patients | scorer_patients=46 crc_patients=46 disjoint |
| PASS | merged | dataset_CHASE_DB1 | n=28 splits={'train': np.int64(16), 'test': np.int64(8), 'val_cal': np.int64(4)} patient+md5 OK |
| PASS | merged | dataset_DRIVE | n=40 splits={'test': np.int64(20), 'train': np.int64(16), 'val_cal': np.int64(4)} patient+md5 OK |
| PASS | merged | dataset_FIVES | n=794 splits={'train': np.int64(515), 'test': np.int64(199), 'val_cal': np.int64(80)} patient+md5 OK |
| PASS | merged | dataset_HRF | n=45 splits={'test': np.int64(30), 'train': np.int64(12), 'val_cal': np.int64(3)} patient+md5 OK |
| PASS | merged | dataset_STARE | n=20 splits={'train': np.int64(12), 'test': np.int64(5), 'val_cal': np.int64(3)} patient+md5 OK |
| PASS | DRIVE | DRIVE_counts | train=20 test=20 |
| PASS | DRIVE | DRIVE_name_overlap | 0 shared filenames |
| PASS | DRIVE | DRIVE_patient_overlap | 0 shared patient_id |
| PASS | DRIVE | DRIVE_md5_train_test | no train↔test identical RGB bytes |
| PASS | DRIVE | DRIVE_md5_within_train | no within-split content dups |
| PASS | DRIVE | DRIVE_md5_within_test | no within-split content dups |
| WARN | DRIVE | DRIVE_method_OOF_CRC | Scorer CV + CRC both use train OOF tables (standard small-n nested protocol; NOT test leakage) |
| PASS | CHASE_DB1 | CHASE_DB1_counts | train=20 test=8 |
| PASS | CHASE_DB1 | CHASE_DB1_name_overlap | 0 shared filenames |
| PASS | CHASE_DB1 | CHASE_DB1_patient_overlap | 0 shared patient_id |
| PASS | CHASE_DB1 | CHASE_DB1_md5_train_test | no train↔test identical RGB bytes |
| PASS | CHASE_DB1 | CHASE_DB1_md5_within_train | no within-split content dups |
| PASS | CHASE_DB1 | CHASE_DB1_md5_within_test | no within-split content dups |
| WARN | CHASE_DB1 | CHASE_DB1_method_OOF_CRC | Scorer CV + CRC both use train OOF tables (standard small-n nested protocol; NOT test leakage) |
| PASS | merged_mitb2 | key_numbers_merged_mitb2 | n_train=571 n_test=262 calibration=patient_halves lambda=0.1832529152655888 |
| PASS | individual_drive | key_numbers_individual_drive | n_train=20 n_test=20 calibration=OOF_on_train_only lambda=0.9411269811735992 |
| PASS | individual_chase | key_numbers_individual_chase | n_train=20 n_test=8 calibration=OOF_on_train_only lambda=0.9555395232881695 |

## Per-dataset (merged)
If all `dataset_*` rows are PASS, **no dataset inside Unified clean has patient or MD5 cross-split leakage**.

## Notes
- Merged V8 uses `metadata_v7_clean.csv` (content-deduped).
- Individual V8 uses official DRIVE / CHASE_DB1 splits; scorer+CRC on train OOF only.
- WARN on OOF CRC = nested calibration on train, **not** peeking at test images.