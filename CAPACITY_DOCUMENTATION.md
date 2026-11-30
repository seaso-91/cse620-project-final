# Clinic Capacity-Based Coverage Documentation

## Overview

The `State` class has been updated to support capacity-based coverage calculations for health clinics. This allows modeling realistic clinic capacity limits rather than using simple binary coverage (0 or 1).

## Features

### Backward Compatibility

The changes are fully backward compatible:
- **Default behavior (clinic_capacity=None)**: Uses binary coverage (original behavior)
- **Capacity-based mode**: Enable by setting `clinic_capacity` to a positive integer

### Initialization

Create a State with clinic capacity:

```python
from state import State

# Binary coverage mode (original behavior)
state = State("Kano", clinic_radius=2.0, clinic_capacity=None)

# Capacity-based mode: each clinic can serve 500 people
state = State("Kano", clinic_radius=2.0, clinic_capacity=500)
```

### Setting/Getting Capacity

You can also set capacity after initialization:

```python
state = State("Kano")

# Check current capacity
print(state.clinic_capacity)  # None (binary mode)

# Enable capacity-based coverage
state.clinic_capacity = 500
print(state.clinic_capacity)  # 500

# Disable capacity-based coverage
state.clinic_capacity = None
```

## How Capacity-Based Coverage Works

### Binary Mode (clinic_capacity=None)
- If a cell is within clinic radius: uncovered_population = 0
- If a cell is outside clinic radius: uncovered_population unchanged
- No-data cells remain no-data

### Capacity-Based Mode (clinic_capacity=integer)

For each clinic:

1. **Find cells within radius** that have uncovered population
2. **Distribute capacity equally** across those cells:
   - capacity_per_cell = clinic_capacity / num_cells_with_uncovered
3. **Reduce uncovered population** in each cell:
   - reduction = min(capacity_per_cell, uncovered_population)
   - new_uncovered = uncovered_population - reduction
4. **Preserve no-data**: Cells with POPULATION_NODATA remain no-data

### Simultaneous Application

All clinics are processed simultaneously and independently:
- Each clinic uses its full capacity
- Clinics in overlapping areas each take capacity from cells
- Cells can be served by multiple clinics (capacity is cumulative)

## Example

```python
state = State("Kano", clinic_radius=2.0, clinic_capacity=500)

# Original population
#   Cell A: 1000 people
#   Cell B: 800 people
#   Cell C: 1500 people (outside radius)

# After masking with 2 clinics:
# Clinic 1 serves cells A, B:
#   capacity_per_cell = 500 / 2 = 250
#   Cell A: 1000 - 250 = 750 uncovered
#   Cell B: 800 - 250 = 550 uncovered

# Clinic 2 serves cells A, B (simultaneous):
#   capacity_per_cell = 500 / 2 = 250
#   Cell A: 750 - 250 = 500 uncovered
#   Cell B: 550 - 250 = 300 uncovered

# Final uncovered population
#   Cell A: 500 people
#   Cell B: 300 people
#   Cell C: 1500 people (unchanged, outside all radii)
```

## Plotting with apply_mask Flag

The `apply_mask` parameter in `plot_population()` now works with capacity-based coverage:

```python
# Plot uncovered population (default)
state.plot_population(apply_mask=True)

# Plot original population
state.plot_population(apply_mask=False)
```

**Important**: No-data cells remain blank in both modes, as they represent regions with no population data.

## Implementation Details

### Key Properties
- `clinic_capacity`: Get/set the clinic capacity (None for binary mode, positive int for capacity mode)
- `uncovered_population`: Returns sum of remaining uncovered population (excluding no-data)

### Internal Methods
- `_mask_population_near_clinic()`: Main calculation method, handles both binary and capacity modes

### Mathematical Notes

The capacity distribution:
1. Finds all cells within clinic radius with uncovered people
2. Divides capacity equally: `capacity_per_cell = clinic_capacity / num_cells`
3. Applies min-limiting: `covered = min(capacity_per_cell, cell_uncovered)`
4. Each cell's uncovered reduces by covered amount

## Testing

Run the included tests:

```bash
# All tests
python -m pytest test_state.py -v

# Capacity-specific tests
python test_capacity.py
```

## Notes

- All capacities are assumed to be positive integers
- Capacity is applied independently by each clinic
- No-data values are preserved throughout calculations
- The implementation is efficient, iterating through cells only once per clinic
