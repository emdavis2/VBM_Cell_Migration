
import csv
from itertools import product

# Define parameter values
grid = {
    "kon_star": [0.05, 0.1, 0.25],
    "koff_star": [0.05, 0.1, 0.25],
    "koff_max": [0.1, 1, 10],
    "sigma_off": [50, 100, 150],
    "nu_sigma": [10, 20, 50],
}

# Generate all parameter combinations
parameter_names = list(grid.keys())

combinations = list(
    product(*[grid[name] for name in parameter_names])
)

# Save combinations to CSV
with open("parameter_grid.csv", "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow(parameter_names)
    writer.writerows(combinations)

print(f"Generated {len(combinations)} parameter combinations.")
