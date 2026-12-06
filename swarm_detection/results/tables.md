| Sequence | Cluster F1 (before / T2 / T2+peel) | ID switches (before / T2 / T2+peel) | Scripted events found: oracle / before / T2+peel | Split/merge events emitted by T2+peel and matched to the script | Small peel-off tracks shown (hit / miss) | Count ratio raw -> calibrated (MAE) | Pipeline FPS |
|---|---|---|---|---|---|---|---|
| demo_path_clear_split | 0.835 / 0.844 / 0.842 | 0 / 0 / 0 | 5 / 1 / 4 of 5 | 3 of 5 | 134 / 15 | 1.15 -> 1.00 (71 -> 50) | 17.6 |
| vipl19_lowup_split3 | 0.990 / 0.990 / 0.985 | 20 / 0 / 4 | 3 / 3 / 3 of 3 | 3 of 3 | 0 / 22 | 1.24 -> 1.08 (73 -> 31) | 18.2 |
| vipl19_oblique_splitmerge | 0.976 / 0.973 / 0.975 | 12 / 2 / 1 | 3 / 3 / 3 of 3 | 3 of 3 | 6 / 3 | 1.19 -> 1.03 (54 -> 17) | 18.9 |
| vipl19_far_a_splitmerge | 0.991 / 0.994 / 0.994 | 0 / 1 / 1 | 4 / 2 / 2 of 4 | 2 of 4 | 0 / 0 | 1.51 -> 1.31 (94 -> 58) | 19.4 |
| vipl19_field_b_split5 | 0.968 / 0.964 / 0.964 | 64 / 2 / 2 | 5 / 5 / 5 of 5 | 5 of 5 | 1 / 0 | 1.06 -> 0.92 (30 -> 30) | 19.0 |
| vipl19_orig_drastic_split | 0.942 / 0.943 / 0.943 | 71 / 1 / 1 | 2 / 2 / 2 of 2 | 2 of 2 | 4 / 9 | 1.27 -> 1.10 (89 -> 52) | 18.6 |

| Sequence | Event | Scripted frame | GT oracle | Before (E3, per frame) | T2+peel event (born / confirmed) |
|---|---|---|---|---|---|
| demo_path_clear_split | split (8 drones) | 46 | 63 | 73 | 73 / 74 |
| demo_path_clear_split | split (1 drones) | 58 | 64 | not found | not found |
| demo_path_clear_split | split (5 drones) | 75 | 102 | not found | not found |
| demo_path_clear_split | split (1 drones) | 90 | 99 | not found | 99 / 100 |
| demo_path_clear_split | split (3 drones) | 103 | 108 | not found | 108 / 109 |
| vipl19_lowup_split3 | split (90 drones) | 26 | 34 | 35 | 35 / 36 |
| vipl19_lowup_split3 | split (70 drones) | 46 | 56 | 57 | 57 / 58 |
| vipl19_lowup_split3 | split (35 drones) | 71 | 90 | 92 | 92 / 93 |
| vipl19_oblique_splitmerge | split (140 drones) | 21 | 28 | 29 | 29 / 30 |
| vipl19_oblique_splitmerge | split (40 drones) | 41 | 52 | 62 | 62 / 63 |
| vipl19_oblique_splitmerge | merge (140 drones) | 101 | 96 | 96 | 94 / 95 |
| vipl19_far_a_splitmerge | split (90 drones) | 23 | 39 | 44 | 44 / 45 |
| vipl19_far_a_splitmerge | split (80 drones) | 41 | 89 | not found | not found |
| vipl19_far_a_splitmerge | split (40 drones) | 73 | 99 | not found | not found |
| vipl19_far_a_splitmerge | merge (90 drones) | 106 | 101 | 101 | 89 / 90 |
| vipl19_field_b_split5 | split (80 drones) | 16 | 31 | 34 | 34 / 35 |
| vipl19_field_b_split5 | split (60 drones) | 36 | 47 | 49 | 49 / 50 |
| vipl19_field_b_split5 | split (40 drones) | 56 | 61 | 64 | 64 / 65 |
| vipl19_field_b_split5 | split (35 drones) | 76 | 88 | 91 | 91 / 92 |
| vipl19_field_b_split5 | split (30 drones) | 91 | 96 | 99 | 99 / 100 |
| vipl19_orig_drastic_split | split (100 drones) | 49 | 53 | 55 | 55 / 56 |
| vipl19_orig_drastic_split | split (100 drones) | 57 | 61 | 62 | 62 / 63 |
