# Delaunay Triangulation

## Possible benchmarks

1. [PBBS](https://cmuparlay.github.io/pbbsbench/benchmarks/delaunayTriangulation.html)
2. 


## Build and Run
Run from the repository root on a CUDA machine (A30: `sm_80`). On a Slurm cluster, first get a GPU node:

```bash
# Reserve one GPU on the cluster.
srun --partition=normal --gres=gpu:1 --time=04:00:00 --pty bash
```

Build and run the included PBBS sample:

```bash
# Build the CUDA program for A30.
nvcc -O3 -std=c++17 -arch=sm_80 -Iinclude src/main.cu src/delaunay.cu src/io.cpp -o delaunay
# Write sample triangles to sample.tri.
./delaunay examples/sample.2dpoints sample.tri
```

`sample.tri` contains the triangles; timings print in the terminal.

## PBBS benchmark

```bash
# Download PBBS and its submodule.
git clone --recurse-submodules https://github.com/cmuparlay/pbbsbench.git "$HOME/pbbsbench"
# Generate PBBS point files in ~/pbbs-points.
bash scripts/generate_pbbs_inputs.sh
# Run five trials per input and save results.
python3 scripts/bench_pbbs.py ./delaunay "$HOME/pbbs-points" "$HOME/pbbs-results"
# Show the recorded timings.
cat "$HOME/pbbs-results/timings.csv"
```

The script runs each PBBS input five times. Results and triangle files are in `~/pbbs-results`.
