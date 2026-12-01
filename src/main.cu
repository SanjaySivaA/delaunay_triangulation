#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include "geometry_types.h"
#include "delaunay.cuh"
#include "io.h"

using namespace std;

void print_usage(const char* prog_name) {
    cout << "Usage: " << prog_name << " [options] <input_file> <output_file>\n"
              << "Options:\n"
              << "  -i, --input <file>     Input 2D points file (PBBS sequencePoint2d format or coordinates)\n"
              << "  -o, --output <file>    Output triangles file (PBBS triangles format)\n"
              << "  -b, --benchmark        Display detailed GPU timing and execution metrics\n"
              << "  -s, --simple           Also export points.txt and triangles.txt for visualization\n"
              << "  -h, --help             Display this help message\n\n"
              << "Workflow:\n"
              << "  " << prog_name << " points.in triangles.out\n"
              << "  " << prog_name << " -i input.2d -o output.tri --benchmark\n";
}

int main(int argc, char** argv) {
    string input_file = "";
    string output_file = "";
    bool show_benchmark = true;
    bool export_simple = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "-i" || arg == "--input") {
            if (i + 1 < argc) input_file = argv[++i];
        } else if (arg == "-o" || arg == "--output") {
            if (i + 1 < argc) output_file = argv[++i];
        } else if (arg == "-b" || arg == "--benchmark") {
            show_benchmark = true;
        } else if (arg == "-s" || arg == "--simple") {
            export_simple = true;
        } else if (arg[0] != '-') {
            if (input_file.empty()) {
                input_file = arg;
            } else if (output_file.empty()) {
                output_file = arg;
            }
        }
    }

    if (input_file.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    //  Read input points
    vector<Point2D> points;
    if (!read_pbbs_points(input_file, points)) {
        cerr << "Failed to read input points from: " << input_file << endl;
        return 1;
    }

    cout << "Loaded " << points.size() << " 2D points from " << input_file << endl;

    // Run Delaunay Triangulation on GPU
    vector<int3> triangles;
    DelaunayStats stats;
    if (!run_delaunay_triangulation(points, triangles, stats)) {
        cerr << "Delaunay triangulation execution failed." << endl;
        return 1;
    }

    // Write PBBS Triangles Output
    if (!output_file.empty()) {
        if (!write_pbbs_triangles(output_file, points, triangles)) {
            cerr << "Failed to write PBBS triangles to: " << output_file << endl;
            return 1;
        }
        cout << "Wrote " << triangles.size() << " Delaunay triangles to " << output_file << endl;
    }

    // Export simple formats for plotting
    if (export_simple) {
        write_simple_points("points.txt", points);
        write_simple_triangles("triangles.txt", triangles);
        cout << "Exported points.txt and triangles.txt for visualization." << endl;
    }

    // Display Benchmark Statistics
    if (show_benchmark) {
        cout << "\n====================================================\n";
        cout << "      GPU Delaunay Triangulation Benchmark Results   \n";
        cout << "====================================================\n";
        cout << " Points Inserted         : " << stats.num_points << "\n";
        cout << " Final Triangles         : " << stats.num_triangles << "\n";
        cout << " Insertion Parallel Waves: " << stats.insertion_rounds << " rounds\n";
        cout << " Lawson Edge Flips       : " << stats.total_flips 
                  << " (" << stats.flip_rounds << " rounds)\n";
        cout << "----------------------------------------------------\n";
        cout << fixed << setprecision(3);
        cout << " Host-to-Device (HtoD)   : " << stats.time_htod_ms << " ms\n";
        cout << " Bounds & Bitonic Sort   : " << stats.time_sort_ms << " ms\n";
        cout << " Point Insertion Phase   : " << stats.time_insertion_ms << " ms\n";
        cout << " Lawson Edge Flip Phase  : " << stats.time_flip_ms << " ms\n";
        cout << " Stream Compaction Filter: " << stats.time_filter_ms << " ms\n";
        cout << " Device-to-Host (DtoH)   : " << stats.time_dtoh_ms << " ms\n";
        cout << "----------------------------------------------------\n";
        cout << " Total GPU Execution Time: " << stats.time_total_gpu_ms << " ms\n";
        cout << "====================================================\n";
    }

    return 0;
}
