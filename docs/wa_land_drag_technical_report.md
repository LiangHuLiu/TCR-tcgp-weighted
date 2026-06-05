# Technical Report: Western Australia Land Drag Tuning

## Purpose

This note summarizes the recent diagnosis and model changes for improving tropical cyclone (TC) track density over Western Australia (WA), especially the inland WA low-density bias in the ERA5 historical experiment.

The focus was the land interaction parameterization in `namelist.py` and `intensity/coupled_fast.py`, particularly the land value used by the FAST intensity model when storms move over land.

## Background

The original setting used a single land coefficient:

```python
Cd_land = 4.7e-3
```

This value looked reasonable for the east coast of Australia, but appeared too large for Western Australia. The concern was that excessive over-land decay could remove simulated storms from the `>=35 kt` density diagnostic too quickly after landfall.

In the current implementation, `Cd_land` is named like a drag coefficient, but in `intensity/coupled_fast.py` it is returned through `_calc_Ck()` when the storm is over land. Therefore, it directly affects the FAST intensity tendency terms `dvdt` and `dmdt` as an over-land exchange/decay coefficient.

## Data Used

Observation-based checks used:

```text
data/IBTrACS.ALL.v04r01.nc
```

The analysis used Australian ocean-to-land crossings from 1980-2021, with wind data from available IBTrACS agencies, especially WMO and BOM winds.

## Initial East/West Australia Split

An initial diagnostic compared observed post-landfall wind decay between western and eastern Australia. The split used:

```text
West Australia: lon < 135E
East Australia: lon >= 135E
Australia domain: 105E-155E, 45S-5S
```

Over the first 6-18 hours inland, WMO/BOM observed landfall decay over west Australia was about 0.80 of east Australia. Based on that ratio, the existing east-coast value was retained and the west-coast value was reduced:

```python
Cd_land_east_au = 4.7e-3
Cd_land_west_au = 3.8e-3
Cd_land_au_split_lon = 135.0
```

The code was updated so Australian land points west of 135E use `Cd_land_west_au`, Australian land points east of 135E use `Cd_land_east_au`, and non-Australian land retains the fallback `Cd_land`.

## Topography-Based Box Check

A proposed low-topography region was then tested:

```text
105E-138E, 45S-19S
```

The hypothesis was that this region has lower terrain and should perhaps use lower land drag. However, direct IBTrACS landfall weakening analysis did not support that change. For WMO/BOM winds over the first 6-18 hours inland, the proposed box had slightly stronger decay than the rest of Australia:

```text
WMO/BOM mean log-decay ratio, proposed box / other Australia ~= 1.07
All agencies mean ratio ~= 1.15
```

Therefore, no change was made for that broad topography-based box.

## New Experiment and Bias Diagnosis

A new experiment was produced at:

```text
data/era5/SH_1980_2021_tcgp_weight_lat_weight_v4_cd_land
```

Visual inspection showed that TC density along the WA coastline improved, but inland WA density remained too low relative to IBTrACS.

To determine whether this was a track problem or an intensity-decay problem, a raw-track versus filtered-track density diagnostic was created:

```text
outputs/wa_density_diagnostics/wa_raw_vs_filtered_density.png
outputs/wa_density_diagnostics/wa_raw_vs_filtered_summary.txt
```

The diagnostic compared:

1. Observed IBTrACS post-35 kt density.
2. Model raw full-track density.
3. Model raw post-genesis density, after first reaching 35 kt.
4. Model filtered density using the existing `>=35 kt` threshold.

The key inland WA diagnostic box was:

```text
112E-126E, 27S-18S
```

Results for this box were:

```text
obs                    mean=0.1863
model_raw_postgen      mean=0.3467
model_filtered_35kt    mean=0.1494

filtered/raw_postgen = 0.431
raw_postgen/obs       = 1.861
filtered/obs          = 0.802
```

Interpretation:

- The model sends many TC tracks inland over WA.
- Raw post-genesis inland density is about 1.86 times observed.
- After the `35 kt` filtering used for track density, inland density drops to about 0.80 times observed.
- About 57% of post-genesis inland WA density is lost because storms fall below 35 kt.

For the NW WA coastal box, the filtered model density was already close to observed:

```text
NW_WA_coastal filtered/obs = 0.979
```

This strongly indicates that the remaining inland WA bias is mainly an over-land intensity survival problem, not a missing-landfall or steering problem.

## Targeted Inland WA Change

To address this without disturbing the improved WA coastline, a separate inland WA coefficient was added:

```python
Cd_land_inland_wa = 3.0e-3
Cd_land_inland_wa_bounds = (112.0, 126.0, -27.0, -18.0)
```

The experiment name was updated to:

```python
exp_name = "SH_1980_2021_tcgp_weight_lat_weight_v4_cd_land_inland_wa"
```

The land coefficient selection logic is now:

```text
inland WA diagnostic box: 3.0e-3
other west Australia land: 3.8e-3
east Australia land: 4.7e-3
other land: fallback 4.7e-3
```

A sanity check confirmed:

```text
inland WA       0.0030
coastal NW WA   0.0038
east Australia  0.0047
outside AU      0.0047
```

The edited files are:

```text
namelist.py
intensity/coupled_fast.py
```

Both passed syntax checking:

```bash
python3 -m py_compile namelist.py intensity/coupled_fast.py
```

## Meaning of Ck and Cd in This Model

In `namelist.py`:

```python
Ck = 1.2e-3
Cd = 1.2e-3
```

`Ck` is the surface enthalpy exchange coefficient over ocean. It controls the exchange of heat and moisture from the sea surface into the storm boundary layer, supporting intensification.

`Cd` is the ocean surface drag coefficient. In this codebase, it is mainly used through the ratio `Ck / Cd` in potential intensity calculations.

Important uses include:

```python
vpot = ds["vmax"] * namelist.PI_reduc * np.sqrt(namelist.Ck / namelist.Cd)
```

in `util/compute.py`, and the potential intensity thermodynamics in `thermo/thermo.py`.

In `intensity/coupled_fast.py`, `Ck` or the land replacement selected by `_calc_land_Ck()` controls terms in the FAST intensity equations. Therefore, lowering the inland WA land coefficient is expected to slow the rate at which simulated storms fall below the 35 kt threshold after landfall.

## Recommended Next Evaluation

After running the new experiment, compare these diagnostics against the previous run:

1. `mean_track_density_difference.png`
2. `observed_track_density.AU.png`
3. `track_density.png`
4. The raw-vs-filtered WA diagnostic in `outputs/wa_density_diagnostics/`

The desired outcome is:

- WA coastal density remains close to observation.
- Inland WA filtered density increases toward observation.
- Raw post-genesis inland density does not become excessively high after filtering.
- East Australia remains stable because its coefficient is unchanged.

If inland WA remains too low, the next tuning step would be to reduce `Cd_land_inland_wa` slightly further, for example from `3.0e-3` to `2.7e-3`. If inland WA becomes too active, increase it toward `3.3e-3` or shrink the inland box.
