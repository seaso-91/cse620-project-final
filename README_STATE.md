# `State` Class

`state.py` defines the `State` class for analyzing population and health-facility coverage in a Nigerian state. It loads a state boundary, clips population raster data to it, finds functional primary-care facilities, and estimates how much population falls within a specified distance of clinics.

## Requirements

Install the packages listed in [`requirements.py`](requirements.py):

```bash
pip install -r requirements.py
```

The file contains pip requirement lines (despite its `.py` extension); it is not an importable Python module.

## Data files

Keep the following files and folders in the project directory:

- `nga_pop_2025_CN_100m_R2025A_v1.tif` — population raster in EPSG:4326. https://hub.worldpop.org/geodata/summary?id=74735
- `GRID3_NGA_Health_Facilities_v4_0_6369839985436932720.csv` — health-facility data.
- `gadm41_NGA_shp/gadm41_NGA_1.shp` and its companion shapefile files — Nigerian state boundaries.

The class uses these relative paths, so run Python with the project directory as the working directory. The boundary file must include a `NAME_1` field and a coordinate reference system. The facility CSV must include `state_standard`, `functional`, `facility_type`, `latitude`, and `longitude` columns.

## Quick start

```python
import matplotlib.pyplot as plt
from state import State

state = State("Kano", clinic_radius=2.0)

print(f"Uncovered population: {state.uncovered_population}")

# Estimate currently uncovered population within 2 km of a proposed clinic.
proposed_location = [(8.5167, 12.0000)]  # (longitude, latitude)
additional_population = state.population_near(
    proposed_location,
    exclude_already_covered=True,
)
print(f"Additional population covered: {additional_population}")

fig, ax = state.plot_population(
    additional_clinic_locations=proposed_location,
    show_clinic_radius=True,
)
plt.show()
```

Coordinates passed to the class are longitude/latitude pairs in EPSG:4326. The example coordinates are illustrative; replace them with the location you want to analyze.

## Constructor

```python
State(name, clinic_radius=2.0, resolution=1)
```

| Argument | Description |
| --- | --- |
| `name` | Exact state name as it appears in the boundary file's `NAME_1` field. |
| `clinic_radius` | Clinic coverage radius in kilometers. Defaults to `2.0`. |
| `resolution` | Positive integer aggregation factor for the population raster. `1` keeps the source cell size; larger values sum population in blocks of `resolution × resolution` cells. Defaults to `1`. Booleans are not accepted as integers. |

Supported names are Abia, Adamawa, Akwa Ibom, Anambra, Bauchi, Bayelsa, Benue, Borno, Cross River, Delta, Ebonyi, Edo, Ekiti, Enugu, Federal Capital Territory, Gombe, Imo, Jigawa, Kaduna, Kano, Katsina, Kebbi, Kogi, Kwara, Lagos, Nasarawa, Niger, Ogun, Ondo, Osun, Oyo, Plateau, Rivers, Sokoto, Taraba, Yobe, and Zamfara.

## Properties

| Property | Description |
| --- | --- |
| `geometry` | State boundary geometry, transformed to EPSG:4326. |
| `population` | Two-dimensional NumPy array of population values clipped to the state boundary. Missing cells use `-99999.0`. |
| `clinics` | List of included clinic coordinates as `(longitude, latitude)` pairs. |
| `clinic_radius` | Current coverage radius in kilometers. Assigning a new value recalculates clinic coverage. |
| `uncovered_population` | Rounded sum of population cells not within the current clinic radius of an included clinic. |

Facilities are included only when their state matches `name`, their status is `Functional`, and their type is one of Clinic, Health Center, Health Post, Primary Health Center, or Primary Health Clinic. Facilities with invalid coordinates or outside the selected state are excluded without displaying a warning during initialization.

## Methods

### `population_near(locations, exclude_already_covered=False)`

Returns the rounded population within the current `clinic_radius` of one or more proposed locations. `locations` should be an iterable of `(longitude, latitude)` pairs. Population cells near multiple proposed locations are counted once.

Set `exclude_already_covered=True` to count only population not already covered by the clinics loaded for the state. An empty locations iterable returns zero. Invalid coordinate shapes or out-of-range coordinates raise `ValueError`.

### `plot_population(...)`

Creates a population map and returns `(figure, axes)`. Call `plt.show()` to display it.

| Argument | Default | Description |
| --- | --- | --- |
| `apply_mask` | `True` | Show population not already covered by clinics. Set to `False` to show all clipped population. |
| `show_clinics` | `True` | Draw the loaded clinic locations. |
| `show_geometry` | `True` | Draw the state boundary. |
| `additional_clinic_locations` | `None` | Optional proposed location or locations as `(longitude, latitude)` pair(s). |
| `show_info` | `True` | Show the radius and uncovered-population summary. |
| `show_clinic_radius` | `False` | Draw coverage-radius outlines around loaded clinics. |

Example:

```python
fig, ax = state.plot_population(
    apply_mask=False,
    show_clinics=True,
    show_geometry=True,
    show_clinic_radius=True,
)
plt.show()
```

## Notes

- The raster must use EPSG:4326 and be north-up and unrotated.
- Distances are calculated in meters using a local Azimuthal Equidistant projection centered on the selected state; the public radius argument is in kilometers.
- The `resolution` factor aggregates population by summing cells; it does not interpolate or average the source data.
- Missing cells are excluded from population calculations and plots. Aggregated cells contain the sum of their valid source cells, or `-99999.0` if all source cells are missing.
