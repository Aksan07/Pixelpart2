/*
 * EffectFilter.hpp
 *
 *  parallel_worlds_3: an effect filter based on edge detection.
 *  Follows the same functor style as GreyFilter / SobelFilter:
 *  the __global__ kernel lives in EffectFilter.cu and operator() wraps
 *  the launch.
 */

#ifndef SRC_EFFECTFILTER_HPP_
#define SRC_EFFECTFILTER_HPP_

#include "ImageFilter.hpp"

/// This class represents a kernel that combines TWO input images:
// the original colour frame and an edge image (e.g. produced by SobelFilter).
// It produces a stylised colour image (comic / cartoon look): where the edge
// response exceeds a threshold, the pixel is drawn as a black outline;
// otherwise the original colour is kept.
//
// As in the OpenCL parallel_worlds_3, the colour frame is uploaded into the
// output buffer (read & written in place) while the edge image lives in its
// own read-only device buffer -- hence the extra dEdge buffer added here.
class EffectFilter: public ImageFilter {
protected:
	/// device buffer holding the edge image
	unsigned char *dEdge;
	/// colour depth of the edge image in bytes
	unsigned int depthEdge;
public:
	EffectFilter(unsigned int dIn, unsigned int dEdge, unsigned int dOut):
		ImageFilter(dIn, dOut), dEdge(nullptr), depthEdge(dEdge) {};
	virtual ~EffectFilter() {
		SAFE_CALL(cudaFree(dEdge));
	};

	/// allocate the extra edge buffer in addition to dInput/dOutput
	virtual void resizeBuffers(unsigned int currWidth, unsigned int currHeight) {
		unsigned int bytesEdge = currWidth * currHeight * depthEdge;
		// grow the edge buffer when the image grows (same test as the base)
		if (currWidth * currHeight > width * height) {
			SAFE_CALL(cudaFree(dEdge));
			SAFE_CALL(cudaMalloc(reinterpret_cast<void**>(&dEdge), bytesEdge));
		}
		// chain to base: this allocates dInput/dOutput and updates width/height
		ImageFilter::resizeBuffers(currWidth, currHeight);
	}

	void operator()(const unsigned char *input, const unsigned char *edgeInput,
					unsigned char *output,
					const unsigned int w, const unsigned int h,
					const float threshold);
};

#endif /* SRC_EFFECTFILTER_HPP_ */
