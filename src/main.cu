#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include "geometry_types.h"
#include "delaunay.cuh"
#include "io.h"

void print_usage(const char* prog_name) {
    std::cout << "Usage: " << prog_name << " [options] <input_file> <output_file>\n"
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

int main(int argc, char** argv){

    return 0;
}