# Delaunay Triangulation

Delaunay triangulation connects a set of points 2D with straight lines to form a grid of triangles without overlapping edges. 

A random triangulation usually creates thin triangles  that cause numerical errors in physics simulations and glitches in graphics. 

A Delaunay triangulation solves this by forming the most equiangular triangles possible(maximizing the minimum angle). 

It follows the empty circle rule, that no point lies inside the circumcircle of a triangle.

## Pseudocode

```py
# Main workflow for GPU Delaunay Triangulation
function gpu_delaunay_triangulation(points, N):
    # 1. Sort points spatially along a 1D Morton curve for cache locality
    bounds = compute_bounding_box_parallel(points)
    morton_keys = compute_morton_keys(points, bounds)
    sort_by_key(morton_keys, points)

    # 2. Add 3 super-triangle vertices and create initial triangle 0
    triangles, neighbors = init_super_triangle(points, N)

    # 3. Insert points into the mesh in parallel waves
    point_insertion_phase(points, triangles, neighbors, N)

    # 4. Flip illegal edges in parallel rounds until zero flips remain
    edge_flip_phase(points, triangles, neighbors)

    # 5. Remove super-triangle vertices and return valid output
    return filter_and_compact_triangles(triangles, N)


# Phase 3: Parallel wave point insertion
function point_insertion_phase(points, triangles, neighbors, N):
    uninserted_count = N
    
    while uninserted_count > 0:
        reset_buffer(tri_winner, -1)

        # Step A & B: Walk mesh to find containing triangle and cast vote
        parallel_for point_id in 0 to N - 1:
            if not inserted[point_id]:
                t = locate_containing_triangle(points, triangles, neighbors, point_id)
                atomic_min(tri_winner[t], point_id)

        # Step C: Split winning triangles into 3 child triangles
        parallel_for t in 0 to num_triangles - 1:
            if tri_winner[t] != -1:
                winner_pt = tri_winner[t]
                inserted[winner_pt] = true
                
                # Allocate 2 new triangle slots atomically
                new_slots = atomic_add(num_triangles, 2)
                split_triangle_1_to_3(triangles, neighbors, t, winner_pt, new_slots)

        # Step D: Update neighbor pointers of split triangles
        parallel_for t in 0 to num_triangles - 1:
            repair_split_neighbors(triangles, neighbors, t)

        uninserted_count = count_uninserted_points(inserted)


# Phase 4: Parallel Lawson edge flipping
function edge_flip_phase(points, triangles, neighbors):
    do:
        reset_buffer(tri_lock, -1)
        reset_buffer(flip_count, 0)

        # Step A: Inspect adjacent triangles and lock non-conflicting pairs
        parallel_for t in 0 to num_triangles - 1:
            for neighbor_n in get_neighbors(t):
                # Enforce ordering t < n to avoid deadlocks
                if neighbor_n > t and violates_empty_circle(points, triangles, t, neighbor_n):
                    # Acquire locks on both triangles atomically
                    if atomic_cas(tri_lock[t], -1, t) == -1:
                        if atomic_cas(tri_lock[neighbor_n], -1, t) == -1:
                            mark_edge_for_flip(t, neighbor_n)
                            atomic_add(flip_count, 1)
                            break
                        else:
                            atomic_write(tri_lock[t], -1) // Release lock on collision

        # Step B & C: Swap diagonal edge and repair neighbor pointers
        parallel_for t in 0 to num_triangles - 1:
            if edge_marked_for_flip(t):
                swap_shared_diagonal(triangles, neighbors, t)
                repair_flipped_neighbors(triangles, neighbors, t)

    while read_host(flip_count) > 0
```

## Benchmarks used

1. [PBBS](https://cmuparlay.github.io/pbbsbench/benchmarks/delaunayTriangulation.html)

## Build and Run
Run from the repository root.
Build and run the included PBBS sample:

```bash
# Build the CUDA program for A30.
nvcc -O3 -std=c++17 -arch=sm_80 -Iinclude src/main.cu src/delaunay.cu src/io.cpp -o delaunay
# Write sample triangles to sample.tri.
./delaunay examples/sample.2dpoints sample.tri
```

For running on the Bhavani cluster, submit the job using `sbatch submit.sh`.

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


![Output of a sample run](assets/delaunay_gpu.png)