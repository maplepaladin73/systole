// graph_probe.cu: the trivial kernel for the capture probe -- one thread
// increments a counter, so a replayed graph of N nodes has an observable
// total and the pure launch-overhead question is isolated from all math.
extern "C" __global__ void tick(unsigned long long * p) {
  if (threadIdx.x == 0 && blockIdx.x == 0) p[0] = p[0] + 1ull;
}
