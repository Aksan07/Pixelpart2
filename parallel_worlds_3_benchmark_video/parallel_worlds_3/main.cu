#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include <cstdio>
#include <string>

#include "CUDAInterface.hpp"
#include "GreyFilter.hpp"
#include "SobelFilter.hpp"
#include "EffectFilter.hpp"
#include "PixelateFilter.hpp"

GreyFilter     greyFilter(3, 1);
SobelFilter    sobelFilter(1, 1);
EffectFilter   effectFilter(3, 1, 3);
PixelateFilter pixelateFilter(3, 3);   // colour in, colour out


// ---------------------------------------------------------------------------
// GpuTimer: times a section of GPU work using CUDA events.
// begin() records a start event, end() a stop event; ms() waits for the stop
// event to complete and returns the elapsed GPU time in milliseconds.
// (Same idea as the reference project's timer.)
// ---------------------------------------------------------------------------
struct GpuTimer {
	cudaEvent_t start;
	cudaEvent_t stop;
	GpuTimer()  { cudaEventCreate(&start); cudaEventCreate(&stop); }
	~GpuTimer() { cudaEventDestroy(start); cudaEventDestroy(stop); }
	void begin() { cudaEventRecord(start); }
	void end()   { cudaEventRecord(stop);  }
	float ms() {
		cudaEventSynchronize(stop);
		float t = 0.0f;
		cudaEventElapsedTime(&t, start, stop);
		return t;
	}
};

// draw readable text onto an image: a thick black outline then thin colour,
// so it shows up on any background.
static void overlay(cv::Mat& img, const std::string& text, int y,
					cv::Scalar color = cv::Scalar(0, 255, 0)) {
	// on single-channel (grey) images a colour is meaningless: use white text
	// with a black outline so it stays readable.
	cv::Scalar fg = (img.channels() == 1) ? cv::Scalar(255) : color;
	cv::Scalar bg = (img.channels() == 1) ? cv::Scalar(0)   : cv::Scalar(0,0,0);
	cv::putText(img, text, cv::Point(10, y),
				cv::FONT_HERSHEY_SIMPLEX, 0.6, bg, 3);
	cv::putText(img, text, cv::Point(10, y),
				cv::FONT_HERSHEY_SIMPLEX, 0.6, fg, 1);
}

// same as overlay() but with an explicit x position (for grid quadrants)
static void overlayAt(cv::Mat& img, const std::string& text, int x, int y,
					  cv::Scalar color = cv::Scalar(0, 255, 0)) {
	cv::putText(img, text, cv::Point(x, y),
				cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 3);
	cv::putText(img, text, cv::Point(x, y),
				cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
}


__host__ int main(int argc, const char** argv) {
	// Input source:
	//   - if a filename is given on the command line, open it as a VIDEO FILE
	//     (e.g.  ./parallel_worlds myclip.mp4)  -> live, moving demo
	//   - otherwise fall back to the still image preview.png
	cv::VideoCapture capture;
	cv::Mat frame;
	bool videoOn = false;

	if (argc > 1) {
		capture.open(argv[1]);              // open the given video file
		videoOn = capture.isOpened();
		if (!videoOn) {
			std::cerr << "Could not open video file: " << argv[1]
					  << "  -- falling back to preview.png" << std::endl;
		}
	}

	if (videoOn) {
		if (!capture.read(frame)) {
			std::cerr << "Video file has no frames." << std::endl;
			exit(3);
		}
	} else {
		std::cerr << "No video file given; using preview.png" << std::endl;
		frame = cv::imread("preview.png");
		if (frame.data == NULL)
			exit(3);
	}

	const unsigned int w = frame.cols;
	const unsigned int h = frame.rows;

	// =====================================================================
	// PART 1: timing benchmark -- run pixelation at block sizes 8/16/32/64
	// and print the average kernel-only and total times.  This runs ONCE at
	// startup (on the first frame) before the live display begins.
	// =====================================================================
	{
		cv::Mat benchOut(h, w, CV_8UC3);
		const unsigned int ITERATIONS = 20;
		const unsigned int blockSizes[] = {8, 16, 32, 64};
		const unsigned int nBlocks = sizeof(blockSizes)/sizeof(blockSizes[0]);

		printf("\nPixelation timing benchmark\n");
		printf("Image: %u x %u   Iterations per block size: %u\n\n", w, h, ITERATIONS);
		printf("%-12s %18s %18s\n", "block size", "kernel avg (ms)", "total avg (ms)");
		printf("------------------------------------------------------------\n");
		for (unsigned int i = 0; i < nBlocks; ++i) {
			double kernelMs = 0.0, totalMs = 0.0;
			pixelateFilter.benchmark(frame.data, benchOut.data, w, h,
									 blockSizes[i], ITERATIONS, kernelMs, totalMs);
			printf("%-12u %18.5f %18.5f\n", blockSizes[i], kernelMs, totalMs);
		}
		printf("------------------------------------------------------------\n");
		printf("Starting live view... (press any key in a window to quit)\n\n");
	}

	// =====================================================================
	// PART 2: live display
	// =====================================================================

	// resulting image after conversion is greyscale
	cv::Mat convertedFrame(h, w, CV_8UC1);

	// resulting image after sobel is a grey edge image
	cv::Mat edgeFrame(h, w, CV_8UC1);

	// image after applying the edge-based effect is colour again
	cv::Mat effectFrame(h, w, CV_8UC3);

	// pixelation results at four different block sizes (all colour, 3 channels)
	cv::Mat pixelate8 (h, w, CV_8UC3);
	cv::Mat pixelate16(h, w, CV_8UC3);
	cv::Mat pixelate32(h, w, CV_8UC3);
	cv::Mat pixelate64(h, w, CV_8UC3);

	// the four pixelation results are tiled into a SINGLE 2x2 grid image
	// (fewer windows = less lag over X11/SSH):
	//   [  8 | 16 ]
	//   [ 32 | 64 ]
	const int gw = w / 2;            // grid cell width
	const int gh = h / 2;            // grid cell height
	cv::Mat pixelGrid(gh * 2, gw * 2, CV_8UC3);
	cv::Mat cell8, cell16, cell32, cell64;

	cv::namedWindow("preview", 0);
	cv::namedWindow("converted", 0);
	cv::namedWindow("edge", 0);
	cv::namedWindow("effect", 0);
	cv::namedWindow("pixelate 8/16/32/64", 0);

	// one GPU timer per filter stage for the live per-frame overlay
	GpuTimer tGrey, tSobel, tEffect, tPix8, tPix16, tPix32, tPix64;

	while (((char)cv::waitKey(10)) <= -1) {
		if (videoOn) {
			// read the next frame; if the video ended, loop back to start
			if (!capture.read(frame) || frame.empty()) {
				capture.set(cv::CAP_PROP_POS_FRAMES, 0); // rewind to frame 0
				if (!capture.read(frame) || frame.empty())
					break; // video has no frames at all -> stop
			}
		}

		// ensure the frame buffer is contiguous (some video frames aren't);
		// the GPU upload assumes tightly packed w*h*3 bytes.
		if (!frame.isContinuous())
			frame = frame.clone();

		tGrey.begin();   greyFilter(frame.data, convertedFrame.data, w, h);                       tGrey.end();
		tSobel.begin();  sobelFilter(convertedFrame.data, edgeFrame.data, w, h, .5f);            tSobel.end();
		tEffect.begin(); effectFilter(frame.data, edgeFrame.data, effectFrame.data, w, h, 90.f); tEffect.end();

		// pixelate the same frame at four different block sizes (each timed)
		tPix8.begin();  pixelateFilter(frame.data, pixelate8.data,  w, h,  8);  tPix8.end();
		tPix16.begin(); pixelateFilter(frame.data, pixelate16.data, w, h, 16);  tPix16.end();
		tPix32.begin(); pixelateFilter(frame.data, pixelate32.data, w, h, 32);  tPix32.end();
		tPix64.begin(); pixelateFilter(frame.data, pixelate64.data, w, h, 64);  tPix64.end();

		// collect per-frame GPU times (ms -> microseconds for display)
		float usGrey   = tGrey.ms()   * 1000.0f;
		float usSobel  = tSobel.ms()  * 1000.0f;
		float usEffect = tEffect.ms() * 1000.0f;
		float usPix8   = tPix8.ms()   * 1000.0f;
		float usPix16  = tPix16.ms()  * 1000.0f;
		float usPix32  = tPix32.ms()  * 1000.0f;
		float usPix64  = tPix64.ms()  * 1000.0f;

		// assemble the 2x2 grid: scale each result down into its quadrant
		cv::resize(pixelate8,  cell8,  cv::Size(gw, gh));
		cv::resize(pixelate16, cell16, cv::Size(gw, gh));
		cv::resize(pixelate32, cell32, cv::Size(gw, gh));
		cv::resize(pixelate64, cell64, cv::Size(gw, gh));
		cell8 .copyTo(pixelGrid(cv::Rect(0,  0,  gw, gh))); // top-left     : 8
		cell16.copyTo(pixelGrid(cv::Rect(gw, 0,  gw, gh))); // top-right    : 16
		cell32.copyTo(pixelGrid(cv::Rect(0,  gh, gw, gh))); // bottom-left  : 32
		cell64.copyTo(pixelGrid(cv::Rect(gw, gh, gw, gh))); // bottom-right : 64

		// label each quadrant with its block size AND live timing (microseconds).
		// the four quadrant origins are: (0,0) (gw,0) (0,gh) (gw,gh).
		overlayAt(pixelGrid, cv::format("8x8: %.1f us",   usPix8),  10,      25);
		overlayAt(pixelGrid, cv::format("16x16: %.1f us", usPix16), gw + 10, 25);
		overlayAt(pixelGrid, cv::format("32x32: %.1f us", usPix32), 10,      gh + 25);
		overlayAt(pixelGrid, cv::format("64x64: %.1f us", usPix64), gw + 10, gh + 25);

		// overlay timing on the grey / edge / effect windows too
		overlay(convertedFrame, cv::format("Grayscale: %.1f us", usGrey),   25);
		overlay(edgeFrame,      cv::format("Sobel: %.1f us",     usSobel),  25);
		overlay(effectFrame,    cv::format("Effect: %.1f us",    usEffect), 25);

		// show the result
		cv::imshow("preview", frame);
		cv::imshow("converted", convertedFrame);
		cv::imshow("edge", edgeFrame);
		cv::imshow("effect", effectFrame);
		cv::imshow("pixelate 8/16/32/64", pixelGrid);
	}

	cv::destroyWindow("preview");
	cv::destroyWindow("converted");
	cv::destroyWindow("edge");
	cv::destroyWindow("effect");
	cv::destroyWindow("pixelate 8/16/32/64");

	return 0;
}
