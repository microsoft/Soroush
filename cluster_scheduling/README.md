# Cluster Scheduling
This folder contains the implementation of `Soroush` for the cluster scheduling use case. Our implementation uses CVXPY v1.2.1 for modeling and the Gurobi optimization solver as the backend. 

## Instructions
Similar to `NCFlow` and `POP`, we need to slightly modify `Gavel` to match the API that Soroush uses (in particular, with
regards to CVXPY). A similar patch file, `gavel_fixes.patch` has been provided that can be applied once `Gavel` is available as a git-module through:

```bash
./setup_gavel.sh
```

The structure of this directory is similar to `traffic_engineering` in terms of benchmarks and algorithms, with `Gavel` replacing the role that the Danna et. al. algorithm fulfilled as the exact Max-Min-Fair baseline.
