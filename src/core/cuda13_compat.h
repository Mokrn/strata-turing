#pragma once
// Build shim: fork targets CUDA 13 graph API names; CUDA 12.x exposes the same
// signatures as the *_v2 entry points (12.3+). Include first so CUDART_VERSION
// is defined before the guard, even in host-only TUs.
#if defined(__has_include)
#  if __has_include(<cuda_runtime_api.h>)
#    include <cuda_runtime_api.h>
#  endif
#endif
#if defined(CUDART_VERSION) && CUDART_VERSION < 13000
static inline cudaError_t cudaGraphNodeGetDependentNodes(cudaGraphNode_t node,
    cudaGraphNode_t* dependentNodes, cudaGraphEdgeData* edgeData, size_t* num) {
  return cudaGraphNodeGetDependentNodes_v2(node, dependentNodes, edgeData, num);
}
static inline cudaError_t cudaGraphAddNode(cudaGraphNode_t* node, cudaGraph_t graph,
    const cudaGraphNode_t* dependencies, const cudaGraphEdgeData* edgeData,
    size_t numDependencies, const cudaGraphNodeParams* nodeParams) {
  return cudaGraphAddNode_v2(node, graph, dependencies, edgeData, numDependencies,
      const_cast<cudaGraphNodeParams*>(nodeParams));
}
#endif
