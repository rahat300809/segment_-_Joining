# V8 Leakage-Free Training Validation

- PASS: **13**
- WARN: **0**
- FAIL: **0**

## Verdict
**NO HARD TEST LEAKAGE FOUND**

| Status | Check | Detail |
|---|---|---|
| PASS | meta_exists | n=927 file=metadata_v7_clean.csv |
| PASS | split_counts | {'train': 571, 'test': 262, 'val_cal': 94} |
| PASS | unique_record_id | all 927 unique |
| PASS | patient_overlap_train_val_cal | 0 shared patient_id |
| PASS | patient_overlap_train_test | 0 shared patient_id |
| PASS | patient_overlap_val_cal_test | 0 shared patient_id |
| PASS | md5_cross_split_csv | no identical MD5 across splits (CSV) |
| PASS | scorer_vs_crc_patients | scorer_patients=46 crc_patients=46 disjoint |
| PASS | dataset_CHASE_DB1 | n=28 patient+md5 OK |
| PASS | dataset_DRIVE | n=40 patient+md5 OK |
| PASS | dataset_FIVES | n=794 patient+md5 OK |
| PASS | dataset_HRF | n=45 patient+md5 OK |
| PASS | dataset_STARE | n=20 patient+md5 OK |