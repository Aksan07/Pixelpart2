/*
 * EffectFilter.cu
 *
 *  parallel_worlds_3: combine the original colour frame with a Sobel edge
 *  image to produce a stylised (comic / cartoon outline) colour image.
 */

#include "EffectFilter.hpp"


/// Actual kernel of the effect filter.
// Reads the colour image (3 bytes/pixel) and the edge image (1 byte/pixel)
// and writes a colour image (3 bytes/pixel).  Where the edge value reaches
// the threshold, the output pixel becomes black (an outline); otherwise the
// original colour is passed through.
// @param[in]  colImg   input colour image pointer (BGR, 3 bytes/pixel)
// @param[in]  edgeImg  input edge image pointer (grey, 1 byte/pixel)
// @param[out] outImg   output colour image pointer (BGR, 3 bytes/pixel)
// @param[in]  w        width of image
// @param[in]  h        height of image
// @param[in]  thr      edge threshold above which an outline is drawn
__global__ void effectKernel(const unsigned char *colImg,
		const unsigned char *edgeImg, unsigned char *outImg,
		unsigned int w, unsigned int h, float thr) {
	unsigned int x = blockIdx.x*blockDim.x + threadIdx.x;
	unsigned int y = blockIdx.y*blockDim.y + threadIdx.y;
	if(y<h) {
		if(x<w) {
			unsigned int idx = x + w*y;          // pixel index (1 byte/pixel)
			unsigned char e = edgeImg[idx];      // edge strength at this pixel
			if((float)e >= thr) {
				// strong edge -> draw a black outline
				outImg[3*idx]   = 0; /* blue  */
				outImg[3*idx+1] = 0; /* green */
				outImg[3*idx+2] = 0; /* red   */
			} else {
				// keep the original colour
				outImg[3*idx]   = colImg[3*idx];   /* blue  */
				outImg[3*idx+1] = colImg[3*idx+1]; /* green */
				outImg[3*idx+2] = colImg[3*idx+2]; /* red   */
			}
		}
	}
}


__host__ void EffectFilter::operator()(const unsigned char *input,
				const unsigned char *edgeInput, unsigned char *output,
				const unsigned int w, const unsigned int h,
				const float threshold) {
	this->prepareBuffers(w,h);
	// upload the colour frame and the edge image to the GPU
	SAFE_CALL(cudaMemcpy(this->dInput,reinterpret_cast<const void*>(input),
				w*h*this->depthIn,cudaMemcpyHostToDevice));
	SAFE_CALL(cudaMemcpy(this->dEdge,reinterpret_cast<const void*>(edgeInput),
				w*h*this->depthEdge,cudaMemcpyHostToDevice));
	effectKernel<<<this->grid,this->threads>>>(dInput,dEdge,dOutput,w,h,threshold);
	SAFE_CALL(cudaGetLastError()); /* catch launch errors */
	SAFE_CALL(cudaMemcpy(reinterpret_cast<void*>(output),this->dOutput,
				w*h*this->depthOut,cudaMemcpyDeviceToHost));
	SAFE_CALL(cudaDeviceSynchronize());
}
