/*
 * PixelateFilter.hpp
 *
 *  A block-average pixelation (mosaic) filter.
 *  Operates on the colour image (3 bytes/pixel in, 3 bytes/pixel out).
 *  Each block x block square of pixels is replaced by the average colour
 *  of that square, producing a smooth mosaic / "pixelated" look.
 */

#ifndef SRC_PIXELATEFILTER_HPP_
#define SRC_PIXELATEFILTER_HPP_

#include "ImageFilter.hpp"

/// default edge length (in pixels) of one mosaic block
constexpr unsigned int PIXELATE_BLOCK = 8;

/// This class represents a kernel used as a pixelation filter as a functor.
// It takes pointers to input and output (colour) images, width, height and
// the mosaic block size, and wraps the kernel launch -- same style as
// GreyFilter.
class PixelateFilter: public ImageFilter {
public:
	PixelateFilter(unsigned int dIn, unsigned int dOut):
		ImageFilter(dIn, dOut) {};

	/// normal use: pixelate with the given block size (default 8)
	void operator()(const unsigned char *input, unsigned char *output,
					const unsigned int w, const unsigned int h,
					const unsigned int block = PIXELATE_BLOCK);

	/// benchmark helper: run pixelation 'iterations' times for a given block
	// size and report the AVERAGE time per call in milliseconds.
	// @param[out] kernelMs  average kernel-only time (GPU compute), via cudaEvent
	// @param[out] totalMs   average total time incl. host<->device copies
	void benchmark(const unsigned char *input, unsigned char *output,
				   const unsigned int w, const unsigned int h,
				   const unsigned int block, const unsigned int iterations,
				   double &kernelMs, double &totalMs);
};

#endif /* SRC_PIXELATEFILTER_HPP_ */
