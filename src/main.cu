#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include "CUDAInterface.hpp"
#include "GreyFilter.hpp"
#include "SobelFilter.hpp"
#include "EffectFilter.hpp"
#include "PixelateFilter.hpp"

GreyFilter     greyFilter(3, 1);
SobelFilter    sobelFilter(1, 1);
EffectFilter   effectFilter(3, 1, 3);
PixelateFilter pixelateFilter(3, 3);   // colour in, colour out


__host__ int main(int argc, const char** argv) {
	cv::VideoCapture capture(0); //0=default, -1=any camera, 1..99=your camera
	cv::Mat frame;

	// camera FORCED OFF: always use preview.png (professor's original behaviour).
	// Remove "&& false" to use a live webcam again.
	bool cameraOn = capture.isOpened() && false;
	if (cameraOn) {
		if (!capture.read(frame))
			exit(3);
	} else {
		std::cerr << "No camera detected" << std::endl;
		frame = cv::imread("preview.png");
		if(frame.data == NULL)
			exit(3);
	}

	const unsigned int w = frame.cols;
	const unsigned int h = frame.rows;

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

	// to keep the display light (fewer windows = less lag over X11/SSH),
	// the four pixelation results are tiled into a SINGLE 2x2 grid image:
	//   [  8 | 16 ]
	//   [ 32 | 64 ]
	// each cell is scaled to half width/height so the grid matches one frame.
	const int gw = w / 2;            // grid cell width
	const int gh = h / 2;            // grid cell height
	cv::Mat pixelGrid(gh * 2, gw * 2, CV_8UC3);
	// small reusable buffers for the down-scaled cells
	cv::Mat cell8, cell16, cell32, cell64;

	cv::namedWindow("preview", 0);
	cv::namedWindow("converted", 0);
	cv::namedWindow("edge", 0);
	cv::namedWindow("effect", 0);
	cv::namedWindow("pixelate 8/16/32/64", 0);

	while (((char)cv::waitKey(10)) <= -1) {
		if (cameraOn && !capture.read(frame))
			exit(3);

		greyFilter(frame.data, convertedFrame.data, w, h);
		sobelFilter(convertedFrame.data, edgeFrame.data, w, h, .5f);
		effectFilter(frame.data, edgeFrame.data, effectFrame.data, w, h, 90.f);

		// pixelate the same frame at four different block sizes
		pixelateFilter(frame.data, pixelate8.data,  w, h,  8);
		pixelateFilter(frame.data, pixelate16.data, w, h, 16);
		pixelateFilter(frame.data, pixelate32.data, w, h, 32);
		pixelateFilter(frame.data, pixelate64.data, w, h, 64);

		// assemble the 2x2 grid: scale each result down into its quadrant
		cv::resize(pixelate8,  cell8,  cv::Size(gw, gh));
		cv::resize(pixelate16, cell16, cv::Size(gw, gh));
		cv::resize(pixelate32, cell32, cv::Size(gw, gh));
		cv::resize(pixelate64, cell64, cv::Size(gw, gh));
		cell8 .copyTo(pixelGrid(cv::Rect(0,  0,  gw, gh))); // top-left     : 8
		cell16.copyTo(pixelGrid(cv::Rect(gw, 0,  gw, gh))); // top-right    : 16
		cell32.copyTo(pixelGrid(cv::Rect(0,  gh, gw, gh))); // bottom-left  : 32
		cell64.copyTo(pixelGrid(cv::Rect(gw, gh, gw, gh))); // bottom-right : 64

		// label each quadrant so it's clear which block size is which
		cv::putText(pixelGrid, "8",  cv::Point(10,      25),     cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0,255,0), 2);
		cv::putText(pixelGrid, "16", cv::Point(gw+10,   25),     cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0,255,0), 2);
		cv::putText(pixelGrid, "32", cv::Point(10,      gh+25),  cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0,255,0), 2);
		cv::putText(pixelGrid, "64", cv::Point(gw+10,   gh+25),  cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0,255,0), 2);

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
