/*
 * benchmark.cu
 *
 *  Measures the time taken by the pixelation filter for different mosaic
 *  block sizes (8, 16, 32, 64).  For each block size it reports the average
 *  over many iterations of:
 *    - kernel-only time  (pure GPU compute, measured with cudaEvents)
 *    - total time        (incl. host<->device memcpy, measured on host clock)
 *
 *  Prints a table to the console and exits -- no GUI windows.
 */

#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include <cstdio>

#include "CUDAInterface.hpp"
#include "PixelateFilter.hpp"


__host__ int main(int argc, const char** argv) {
	// load the test image (same fallback image used by the demo)
	cv::Mat frame = cv::imread("preview.png");
	if (frame.data == NULL) {
		std::cerr << "Could not load preview.png (run from the build dir)."
				  << std::endl;
		return 3;
	}

	const unsigned int w = frame.cols;
	const unsigned int h = frame.rows;

	cv::Mat outFrame(h, w, CV_8UC3);

	PixelateFilter pixelateFilter(3, 3);

	// how many times to run each block size; the reported numbers are averages
	const unsigned int ITERATIONS = 100;

	// the block sizes the professor asked for
	const unsigned int blockSizes[] = {8, 16, 32, 64};
	const unsigned int nBlocks = sizeof(blockSizes)/sizeof(blockSizes[0]);

	printf("\nPixelation timing benchmark\n");
	printf("Image: %u x %u   Iterations per block size: %u\n\n", w, h, ITERATIONS);
	printf("%-12s %18s %18s\n", "block size", "kernel avg (ms)", "total avg (ms)");
	printf("------------------------------------------------------------\n");

	for (unsigned int i = 0; i < nBlocks; ++i) {
		double kernelMs = 0.0, totalMs = 0.0;
		pixelateFilter.benchmark(frame.data, outFrame.data, w, h,
								 blockSizes[i], ITERATIONS, kernelMs, totalMs);
		printf("%-12u %18.5f %18.5f\n", blockSizes[i], kernelMs, totalMs);
	}

	printf("------------------------------------------------------------\n\n");
	return 0;
}
