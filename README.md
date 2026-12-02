# Delaunay Triangulation

## Possible benchmarks

1. [PBBS](https://cmuparlay.github.io/pbbsbench/benchmarks/delaunayTriangulation.html)
2. 

## Build and Run

Build from the repository directory with the CUDA toolkit. The `sm_80` target is for an NVIDIA A30 GPU.

```bash
nvcc -O3 -std=c++17 -arch=sm_80 -Iinclude src/main.cu src/delaunay.cu src/io.cpp -o delaunay
```

Run the included 1,000-point PBBS sample:

```bash
./delaunay examples/sample.2dpoints sample.tri
```

The program writes PBBS triangles to `sample.tri` and prints the triangle count and GPU timings in the terminal.
