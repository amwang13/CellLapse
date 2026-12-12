# Result tables

The tables behind the supplementary tables of the paper. Every difference is CellLapse minus
the comparator on the same withheld day, the same seed and the same gene space, with a 95%
interval from the paired withheld days.

| File | Rows | Contents |
| --- | --- | --- |
| `ablation_master_table.csv` | 185 | Every ablation comparison in the paper: which component was removed, the sampling design, the sequenced days, the course, the read-out, the paired difference and its interval. |
| `ablation_matched_table.csv` | 146 | The same comparisons restricted to arms that share a sampling design and a set of withheld days, so each row is a matched pair. |
| `ablation_matched_summary.csv` | 13 | One row per component tested: how many comparisons were made, how many intervals exclude zero and how many of those favor CellLapse. |
| `sampling_guidance_table.csv` | 38 | Whether a read-out points the same way in two sampling designs, per withheld day. |
| `subpop_sensitivity_counts.csv` | 17 | Sub-population recovery per gene panel and arm under four abundance criteria, with absolute errors and the counts of under- and over-estimated populations. |
| `subpop_sensitivity_paired.csv` | 98 | The paired day-weighted difference between CellLapse and each comparator for each criterion, with its interval. |

`arm_kind` and `comparator_kind` separate published generators from the measured-cell references
built for this study. A measured-cell reference mixes or reuses cells that were sequenced on other
days; it is not a generative model and cannot produce a day that was never sequenced.
