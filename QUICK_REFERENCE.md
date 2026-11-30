# Quick Reference: Clinic Capacity-Based Coverage

## Quick Start

```python
from state import State

# Binary mode (original - default)
state = State("Kano")

# Capacity-based mode
state = State("Kano", clinic_capacity=500)

# Change mode dynamically
state.clinic_capacity = 1000  # Enable capacity mode
state.clinic_capacity = None  # Back to binary mode
```

## Comparison: Binary vs Capacity-Based

### Binary Mode (clinic_capacity=None)
```
Original:     [100, 200, 150]
In radius:    [X,   X,   -  ]
Result:       [0,   0,   150]
```

### Capacity-Based Mode (clinic_capacity=100)
```
Original:     [100, 200, 150]
In radius:    [X,   X,   -  ]
Capacity per cell: 100 / 2 = 50

Cell coverage:
  Cell 1: min(50, 100) = 50 → 100 - 50 = 50
  Cell 2: min(50, 200) = 50 → 200 - 50 = 150

Result:       [50,  150, 150]
```

## Key Properties & Methods

| Feature | Property/Method | Returns |
|---------|----------------|---------|
| Get capacity | `state.clinic_capacity` | int or None |
| Set capacity | `state.clinic_capacity = 500` | — |
| Uncovered total | `state.uncovered_population` | int (sum) |
| Plot with mask | `state.plot_population(apply_mask=True)` | (fig, ax) |
| Get clinics | `state.clinics` | list of (lon, lat) |
| Clinic radius | `state.clinic_radius` | float (km) |

## Common Scenarios

### Scenario 1: Compare binary vs capacity coverage
```python
state = State("Kano", clinic_radius=2.0)

# Binary mode
state.clinic_capacity = None
binary_uncovered = state.uncovered_population
print(f"Binary mode uncovered: {binary_uncovered}")

# Capacity mode
state.clinic_capacity = 500
capacity_uncovered = state.uncovered_population
print(f"Capacity mode (500) uncovered: {capacity_uncovered}")

# Higher capacity
state.clinic_capacity = 1000
higher_capacity_uncovered = state.uncovered_population
print(f"Capacity mode (1000) uncovered: {higher_capacity_uncovered}")
```

### Scenario 2: Plot coverage comparison
```python
import matplotlib.pyplot as plt

state = State("Kano", clinic_capacity=500)

# Plot uncovered population with capacity-based coverage
fig1, ax1 = state.plot_population(apply_mask=True)
ax1.set_title("Uncovered Population (Capacity-Based)")

# Switch to binary and plot again
state.clinic_capacity = None
fig2, ax2 = state.plot_population(apply_mask=True)
ax2.set_title("Uncovered Population (Binary)")

plt.show()
```

### Scenario 3: Test different capacities
```python
state = State("Kano", clinic_radius=2.0)

capacities = [100, 250, 500, 1000, 2000]
for cap in capacities:
    state.clinic_capacity = cap
    uncovered = state.uncovered_population
    coverage_rate = (1 - uncovered / state._population[state._population != -99999].sum()) * 100
    print(f"Capacity {cap:4d}: {uncovered:8d} uncovered ({coverage_rate:5.1f}% covered)")
```

## Important Notes

1. **No-data cells stay blank**: Cells with POPULATION_NODATA never change value
2. **All clinics apply simultaneously**: Each clinic processes independently
3. **Equal distribution within clinic radius**: Capacity splits evenly among cells with uncovered population
4. **Validation**: Both radius and capacity must be valid numbers
5. **Backward compatible**: Existing code works unchanged with default clinic_capacity=None

## Common Issues & Solutions

| Issue | Solution |
|-------|----------|
| clinic_capacity is not an integer | Use `state.clinic_capacity = int(value)` |
| clinic_capacity is negative or zero | Use positive integer or None |
| No-data cells show as 0 when masked | Expected behavior - they're masked and appear blank |
| Uncovered population seems wrong | Check apply_mask flag in plot_population |
| Capacity doesn't seem to have effect | Verify clinic_capacity is not None |

## Performance Notes

- Capacity-based calculation is O(n*c) where n = cells in radius, c = number of clinics
- Each clinic processes its cells once
- Results are cached until radius or capacity changes
- For typical states: < 1 second calculation time
