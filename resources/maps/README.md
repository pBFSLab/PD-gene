# Left cortical abnormality maps

![Left cortical abnormality maps](overview_lh.png)

The files contain group-level case–control abnormality indices. PD denotes the PFN-PD cohort. All maps use the left hemisphere of the Schaefer 500 atlas (7-network ordering).

| Cohort | Functional connectivity (FC) | Cortical thickness (CT) | Surface area (SA) |
| --- | --- | --- | --- |
| PFN-PD | [PD_FC](PD_FC_lh.png) | [PD_CT](PD_CT_lh.png) | [PD_SA](PD_SA_lh.png) |
| ALS | [ALS_FC](ALS_FC_lh.png) | — | — |
| ET | [ET_FC](ET_FC_lh.png) | — | — |
| DYT | [DYT_FC](DYT_FC_lh.png) | — | — |

## File formats

Each prefix identifies one cohort and modality.

* `*_250.txt` contains 250 parcel values in a single column without a header. Row 1 corresponds to left parcel 1. These files retain their original names for compatibility with the analysis scripts.
* `*_lh.func.gii` contains a single floating-point metric on the 40,962-vertex left fsaverage6 surface. Each cortical vertex takes the value of its parcel. The medial wall is marked as NaN. A cortical value of zero is valid.
* `*_lh.png` shows lateral and medial views rendered with Connectome Workbench 1.5.0 on the study's fsaverage6 surface. Each PNG is 2,400 × 880 pixels at 600 dpi.

## Display

FC uses Purples. CT and SA use Greens. The display range is 0 to 0.3, with values at or above 0.3 shown in the darkest color. The numeric files retain the full range. The Workbench previews use per-parcel color tables derived from the metric values. Workbench may use a different default palette when opening the metric alone. The gray medial wall is excluded.

The PFN-PD maps correspond to Fig. 1b. Fig. 2a shows the PFN-PD FC and CT maps, and Fig. 7a shows FC across all four cohorts.
