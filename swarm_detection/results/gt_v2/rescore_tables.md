| Sequence | Cluster F1 old GT -> v2 (P / R v2) | ID switches old -> v2 | Events found, old lineage (tol 8) | Events found, v2 image-space (tol 5), mean abs lag | Tracker events with no GT match old -> v2 | Count ratio vs >=1 px drones | Count ratio vs >=4 px drones | Frames with count inside [>=4 px, >=1 px] |
|---|---|---|---|---|---|---|---|---|
| demo_path_clear_split | 0.842 -> 0.868 (0.969 / 0.786) | 0 -> 1 | 0 of 0 | 2 of 2, 3.000 fr | 13 -> 3 | 1.00 | 1.35 | 18% |
| vipl19_lowup_split3 | 0.985 -> 0.988 (0.990 / 0.987) | 4 -> 4 | 2 of 3 | 3 of 3, 0.333 fr | 9 -> 8 | 1.08 | 1.13 | 12% |
| vipl19_oblique_splitmerge | 0.975 -> 0.977 (1.000 / 0.955) | 1 -> 2 | 5 of 7 | 6 of 7, 0.667 fr | 1 -> 0 | 1.03 | 1.39 | 35% |
| vipl19_far_a_splitmerge | 0.994 -> 0.956 (1.000 / 0.916) | 1 -> 1 | 2 of 2 | 2 of 3, 0.500 fr | 0 -> 0 | 1.31 | 24.48 | 5% |
| vipl19_field_b_split5 | 0.964 -> 0.965 (0.997 / 0.935) | 2 -> 2 | 4 of 4 | 5 of 5, 0.600 fr | 1 -> 0 | 0.92 | 1.50 | 79% |
| vipl19_orig_drastic_split | 0.943 -> 0.945 (0.978 / 0.914) | 1 -> 0 | 1 of 3 | 2 of 2, 1.000 fr | 4 -> 2 | 1.10 | 1.48 | 30% |

| Sequence | Scripted 3D event | Drones | Scripted frame | Image-space frame (v2) | Status | T2 event frame | T2 lag vs scripted | T2 lag vs image |
|---|---|---|---|---|---|---|---|---|
| demo_path_clear_split | split | 8 | 46 | 72 | resolved | 73 | 27 | 1 |
| demo_path_clear_split | split | 1 | 58 | 81 | resolved | - | - | - |
| demo_path_clear_split | split | 5 | 75 | 99 | resolved_weak | - | - | - |
| demo_path_clear_split | split | 1 | 90 | 99 | resolved | 99 | 9 | 0 |
| demo_path_clear_split | split | 3 | 103 | 108 | resolved | 108 | 5 | 0 |
| vipl19_lowup_split3 | split | 90 | 26 | 34 | resolved | 35 | 9 | 1 |
| vipl19_lowup_split3 | split | 70 | 46 | 57 | resolved | 57 | 11 | 0 |
| vipl19_lowup_split3 | split | 35 | 71 | 92 | resolved | 92 | 21 | 0 |
| vipl19_oblique_splitmerge | split | 140 | 21 | 30 | resolved | 29 | 8 | -1 |
| vipl19_oblique_splitmerge | split | 40 | 41 | 62 | resolved_weak | 62 | 21 | 0 |
| vipl19_oblique_splitmerge | merge | 140 | 101 | 93 | resolved | 94 | -7 | 1 |
| vipl19_far_a_splitmerge | split | 90 | 23 | 44 | resolved | 44 | 21 | 0 |
| vipl19_far_a_splitmerge | split | 80 | 41 | 107 | resolved_weak | - | - | - |
| vipl19_far_a_splitmerge | split | 40 | 73 | 107 | resolved | - | - | - |
| vipl19_far_a_splitmerge | merge | 90 | 106 | 88 | resolved | 89 | -17 | 1 |
| vipl19_field_b_split5 | split | 80 | 16 | 35 | resolved | 34 | 18 | -1 |
| vipl19_field_b_split5 | split | 60 | 36 | 50 | resolved | 49 | 13 | -1 |
| vipl19_field_b_split5 | split | 40 | 56 | 64 | resolved | 64 | 8 | 0 |
| vipl19_field_b_split5 | split | 35 | 76 | 92 | resolved | 91 | 15 | -1 |
| vipl19_field_b_split5 | split | 30 | 91 | 99 | resolved | 99 | 8 | 0 |
| vipl19_orig_drastic_split | split | 100 | 49 | 56 | resolved | 55 | 6 | -1 |
| vipl19_orig_drastic_split | split | 100 | 57 | 63 | resolved | 62 | 5 | -1 |
