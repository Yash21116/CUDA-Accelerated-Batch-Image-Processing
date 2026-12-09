#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " \
                  << cudaGetErrorString(err) << std::endl; \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

// Kernel 1: Convert BGR image to grayscale
__global__ void bgrToGray(
    const unsigned char* src,
    unsigned char* gray,
    int width, int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;
    int p = idx * 3;

    unsigned char b = src[p];
    unsigned char g = src[p + 1];
    unsigned char r = src[p + 2];

    gray[idx] = static_cast<unsigned char>(
        0.114f * b + 0.587f * g + 0.299f * r
    );
}

// Boundary handling for image pixels
__device__ int clampPixel(int value, int limit) {
    if (value < 0) return 0;
    if (value >= limit) return limit - 1;
    return value;
}

// Kernel 2: 3x3 Gaussian blur
__global__ void gaussianBlur(
    const unsigned char* src,
    unsigned char* dst,
    int width, int height) {

    const int weights[3][3] = {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int sum = 0;

    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {

            int px = clampPixel(x + dx, width);
            int py = clampPixel(y + dy, height);

            sum += weights[dy + 1][dx + 1] *
                   src[py * width + px];
        }
    }

    dst[y * width + x] = (sum + 8) / 16;
}

// Kernel 3: Sobel edge detection
__global__ void sobelEdges(
    const unsigned char* src,
    unsigned char* dst,
    int width, int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int xm = clampPixel(x - 1, width);
    int xp = clampPixel(x + 1, width);
    int ym = clampPixel(y - 1, height);
    int yp = clampPixel(y + 1, height);

    int a = src[ym * width + xm];
    int b = src[ym * width + x];
    int c = src[ym * width + xp];

    int d = src[y * width + xm];
    int f = src[y * width + xp];

    int g = src[yp * width + xm];
    int h = src[yp * width + x];
    int j = src[yp * width + xp];

    int gx = -a + c - 2*d + 2*f - g + j;
    int gy = -a - 2*b - c + g + 2*h + j;

    int magnitude = abs(gx) + abs(gy);

    dst[y * width + x] =
        static_cast<unsigned char>(
            magnitude > 255 ? 255 : magnitude
        );
}

// CPU reference pipeline
void cpuPipeline(
    const cv::Mat& input,
    cv::Mat& gray,
    cv::Mat& blur,
    cv::Mat& edges) {

    cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);

    cv::GaussianBlur(
        gray, blur, cv::Size(3, 3), 0
    );

    cv::Mat gx, gy, ax, ay;

    cv::Sobel(blur, gx, CV_16S, 1, 0, 3);
    cv::Sobel(blur, gy, CV_16S, 0, 1, 3);

    cv::convertScaleAbs(gx, ax);
    cv::convertScaleAbs(gy, ay);

    cv::add(ax, ay, edges);
}

// GPU pipeline
void gpuPipeline(
    const cv::Mat& input,
    cv::Mat& gray,
    cv::Mat& blur,
    cv::Mat& edges) {

    cv::Mat image = input.isContinuous()
        ? input : input.clone();

    int width = image.cols;
    int height = image.rows;

    size_t pixels = (size_t)width * height;
    size_t colorBytes = pixels * 3;
    size_t grayBytes = pixels;

    unsigned char *d_input = nullptr;
    unsigned char *d_gray = nullptr;
    unsigned char *d_blur = nullptr;
    unsigned char *d_edges = nullptr;

    CUDA_CHECK(cudaMalloc((void**)&d_input, colorBytes));
    CUDA_CHECK(cudaMalloc((void**)&d_gray, grayBytes));
    CUDA_CHECK(cudaMalloc((void**)&d_blur, grayBytes));
    CUDA_CHECK(cudaMalloc((void**)&d_edges, grayBytes));

    CUDA_CHECK(cudaMemcpy(
        d_input, image.data, colorBytes,
        cudaMemcpyHostToDevice
    ));

    dim3 block(16, 16);

    dim3 grid(
        (width + 15) / 16,
        (height + 15) / 16
    );

    bgrToGray<<<grid, block>>>(
        d_input, d_gray, width, height
    );

    gaussianBlur<<<grid, block>>>(
        d_gray, d_blur, width, height
    );

    sobelEdges<<<grid, block>>>(
        d_blur, d_edges, width, height
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    gray.create(height, width, CV_8UC1);
    blur.create(height, width, CV_8UC1);
    edges.create(height, width, CV_8UC1);

    CUDA_CHECK(cudaMemcpy(
        gray.data, d_gray, grayBytes,
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaMemcpy(
        blur.data, d_blur, grayBytes,
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaMemcpy(
        edges.data, d_edges, grayBytes,
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_gray));
    CUDA_CHECK(cudaFree(d_blur));
    CUDA_CHECK(cudaFree(d_edges));
}

int main(int argc, char** argv) {

    fs::path inputDir =
        argc > 1 ? argv[1] : "data/input";

    fs::path outputDir =
        argc > 2 ? argv[2] : "output";

    if (!fs::exists(inputDir)) {
        std::cerr << "Input folder not found!\n";
        return 1;
    }

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    std::cout << "GPU: " << prop.name << "\n";

    fs::create_directories(outputDir / "grayscale");
    fs::create_directories(outputDir / "blur");
    fs::create_directories(outputDir / "edges");

    std::ofstream csv(outputDir / "timings.csv");

    csv << "filename,width,height,cpu_ms,gpu_ms\n";

    int count = 0;
    double cpuTotal = 0;
    double gpuTotal = 0;

    for (const auto& entry :
         fs::directory_iterator(inputDir)) {

        if (!entry.is_regular_file()) continue;

        std::string ext = entry.path().extension().string();

        std::transform(
            ext.begin(), ext.end(), ext.begin(),
            [](unsigned char c) { return std::tolower(c); }
        );

        if (ext != ".png" && ext != ".jpg" &&
            ext != ".jpeg" && ext != ".bmp" &&
            ext != ".ppm") continue;

        cv::Mat image = cv::imread(
            entry.path().string(),
            cv::IMREAD_COLOR
        );

        if (image.empty()) continue;

        cv::Mat cpuGray, cpuBlur, cpuEdges;

        auto cpuStart = Clock::now();

        cpuPipeline(
            image, cpuGray, cpuBlur, cpuEdges
        );

        auto cpuEnd = Clock::now();

        double cpuMs =
            std::chrono::duration<double, std::milli>(
                cpuEnd - cpuStart
            ).count();

        cv::Mat gpuGray, gpuBlur, gpuEdges;

        auto gpuStart = Clock::now();

        gpuPipeline(
            image, gpuGray, gpuBlur, gpuEdges
        );

        auto gpuEnd = Clock::now();

        double gpuMs =
            std::chrono::duration<double, std::milli>(
                gpuEnd - gpuStart
            ).count();

        std::string name =
            entry.path().stem().string() + ".png";

        cv::imwrite(
            (outputDir / "grayscale" / name).string(),
            gpuGray
        );

        cv::imwrite(
            (outputDir / "blur" / name).string(),
            gpuBlur
        );

        cv::imwrite(
            (outputDir / "edges" / name).string(),
            gpuEdges
        );

        csv << entry.path().filename().string() << ","
            << image.cols << ","
            << image.rows << ","
            << cpuMs << ","
            << gpuMs << "\n";

        cpuTotal += cpuMs;
        gpuTotal += gpuMs;
        count++;

        std::cout
            << "[" << count << "] "
            << entry.path().filename().string()
            << " CPU: " << cpuMs
            << " ms GPU: " << gpuMs
            << " ms\n";
    }

    csv.close();

    if (count == 0) {
        std::cerr << "No valid images processed!\n";
        return 1;
    }

    std::cout << "\n===== FINAL RESULTS =====\n";

    std::cout << "Images processed: "
              << count << "\n";

    std::cout << "CPU total: "
              << cpuTotal << " ms\n";

    std::cout << "GPU total: "
              << gpuTotal << " ms\n";

    std::cout << "CPU average: "
              << cpuTotal / count << " ms\n";

    std::cout << "GPU average: "
              << gpuTotal / count << " ms\n";

    std::cout << "CPU/GPU speedup: "
              << cpuTotal / gpuTotal << "x\n";

    std::cout << "Results saved to: "
              << outputDir << "\n";

    return 0;
}
