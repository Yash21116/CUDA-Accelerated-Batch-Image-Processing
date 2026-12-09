# \# CUDA-Accelerated Batch Image Processing

# 

# \## Project Overview

# 

# This project implements a GPU-accelerated batch image-processing pipeline using custom NVIDIA CUDA kernels.

# 

# It processes 200 synthetic images (256 × 256 pixels) and performs:

# 

# 1\. BGR-to-grayscale conversion

# 2\. Gaussian blur

# 3\. Sobel edge detection

# 

# The project compares CPU processing using OpenCV with GPU processing using custom CUDA kernels.

# 

# \## Technologies Used

# 

# \- C++

# \- NVIDIA CUDA

# \- OpenCV

# \- Python

# \- NumPy

# \- Google Colab

# \- NVIDIA Tesla T4 GPU

# 

# \## Project Structure

# 

# ```text

# cuda-batch-image-processing/

# │

# ├── src/

# │   └── main.cu

# │

# ├── scripts/

# │   └── generate\_dataset.py

# │

# ├── data/

# │   └── input/

# │

# ├── output/

# │   ├── grayscale/

# │   ├── blur/

# │   ├── edges/

# │   └── timings.csv

# │

# ├── screenshots/

# │

# └── README.md

# ```

# 

# \## Dataset Generation

# 

# The project uses 200 synthetic PNG images, each with dimensions of 256 × 256 pixels.

# 

# The images contain gradient patterns, random noise, and circular shapes. A fixed random seed ensures reproducible dataset generation.

# 

# \### Requirements

# 

# Install Python dependencies:

# 

# ```bash

# pip install numpy opencv-python

# ```

# 

# \### Generate the Dataset

# 

# Run the following command from the project root directory:

# 

# ```bash

# python scripts/generate\_dataset.py

# ```

# 

# The script creates the `data/input/` directory if it does not already exist and generates 200 images:

# 

# ```text

# data/

# └── input/

# &#x20;   ├── image\_000.png

# &#x20;   ├── image\_001.png

# &#x20;   ├── image\_002.png

# &#x20;   ├── ...

# &#x20;   └── image\_199.png

# ```

# 

# \## CUDA Implementation

# 

# Three custom CUDA kernels are implemented:

# 

# \- `bgrToGray`: Converts color images to grayscale.

# \- `gaussianBlur`: Applies a 3 × 3 Gaussian filter.

# \- `sobelEdges`: Detects edges using Sobel gradients.

# 

# Each kernel processes image pixels in parallel using CUDA threads.

# 

# \## Compilation

# 

# Requirements:

# \- NVIDIA CUDA Toolkit

# \- OpenCV development libraries

# \- C++17-compatible compiler

# 

# Compile the CUDA program:

# 

# ```bash

# nvcc -std=c++17 -O2 -arch=sm\_75 src/main.cu -o cuda\_image\_batch $(pkg-config --cflags --libs opencv4)

# ```

# 

# The `sm\_75` architecture flag targets NVIDIA T4 GPUs.

# 

# \## Running the Application

# 

# After generating the dataset and compiling the program, execute:

# 

# ```bash

# ./cuda\_image\_batch data/input output

# ```

# 

# The program processes the input images and saves the results in the output directory.

# 

# \## Output

# 

# The program generates:

# 

# \- Grayscale images

# \- Gaussian-blurred images

# \- Sobel edge-detection images

# \- A CSV file containing CPU and GPU execution timings

# 

# \## Performance Results

# 

# Execution environment: NVIDIA Tesla T4 GPU.

# 

# Dataset: 200 images, each 256 × 256 pixels.

# 

# | Metric | CPU | GPU |

# |---|---:|---:|

# | Average processing time per image (excluding largest GPU outlier) | 0.2720 ms | 0.4409 ms |

# | Median processing time per image | 0.2663 ms | 0.4343 ms |

# 

# The GPU implementation performs real CUDA computation, but for this relatively small image size, memory transfers and allocation overhead make end-to-end GPU execution slower than CPU execution.

# 

# The largest GPU timing was 202.258 ms, considerably higher than the other measurements. It is retained in the original CSV results and excluded only from the adjusted average above.

# 

# These results illustrate the importance of workload size and data-transfer overhead in GPU performance.











# \## Execution Evidence

# 

# \### GPU Information

# !\[GPU Information](screenshots/gpu\_info.png)

# 

# \### CUDA Execution

# !\[CUDA Execution](screenshots/cuda\_execution.png)

# 

# \### Benchmark Results

# !\[Benchmark Results](screenshots/benchmark\_results.png)



# \## Conclusion

# 

# This project demonstrates practical CUDA programming, GPU kernel development, parallel image processing, synthetic dataset generation, and CPU-versus-GPU performance analysis.

# 

# It also highlights that GPU acceleration does not guarantee faster end-to-end execution for small workloads, particularly when memory-transfer and allocation overheads are significant.



