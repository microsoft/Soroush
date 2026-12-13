# Traffic Engineering
This folder contains implementation of `Soroush` for the traffic engineering usecase.
Our implementation uses Gurobi optimization solver as the backend.

## Instructions
We use the topologies and traffic distributions from `NCFlow`. Some versions of our solvers also use `POP` as a baseline.
Both of these we need to slightly patch, as they use old APIs. The patch files `ncflow_fixes.patch` and `pop_fixes.patch` are
the necessary changes that need to be applied once they are available as submodules.

* To apply these patches, simply clone the submodules and run:
```bash
./setup_ncflow.sh
```

## Structure

- `alg` contains disjoint implementations of all algorithms, plus some improved versions of each baseline for a stronger comparison.
- `benchmark` includes several benchmarks used to derive the results of the paper. Most importantly:
    - `danna_practical.py` generates exact Max-Min-Fair baselines from Danna et. al. which we use to verify the quality of solutions.
    - `swan.py` generates baselines using SWAN, the closest comparison to Soroush.
    Other benchmarks are geared towards specific algorithms and scenarios. To tune these, and the topology and matrices that they target, simply edit the values in the `__init__.py` file.
- `scripts` and `utilities` and helper definitions used to parse, store and read result files through logs.
