// Name: Jose Salinas
// Course: CS 6370
// Professor: Meilin Liu
// Date: 10/28/2026
// Project Name: Project 4 Histogram

#include <cstdlib>
#include <iostream>
#include <stdio.h>

struct CudaTimedEvents {
  cudaEvent_t start_d;
  cudaEvent_t stop_d;
  float milliseconds = 0;
  CudaTimedEvents() {
    cudaEventCreate(&start_d);
    cudaEventCreate(&stop_d);
  }
  void startTimer() { cudaEventRecord(start_d, 0); }
  void stopTimer() {
    cudaEventRecord(stop_d, 0);
    cudaEventSynchronize(stop_d);
    float appendMilliseconds = 0;
    cudaEventElapsedTime(&appendMilliseconds, start_d, stop_d);
    milliseconds += appendMilliseconds;
  }
  float time() { return milliseconds; }
  void printTime() {
    float milliseconds = time();
    printf("GPU time taken %f ms\n", milliseconds);
  }
};
struct HostTimedEvents {
  clock_t start;
  clock_t diff;
  void startTimer() { start = clock(); }
  void stopTimer() { diff = clock() - start; }
  float time() { return static_cast<float>(diff) * 1000 / CLOCKS_PER_SEC; }
  void printTime() {
    float milliseconds = time();
    printf("CPU time taken %f ms\n", milliseconds);
  }
};
__global__ void histo_kernel(unsigned char *buffer, long size,
                             unsigned int *histo) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  // stride is total number of threads
  int stride =
      blockDim.x * gridDim.x; // All threads handle blockDim.x * gridDim.x
  // consecutive elements in one loop iteration
  while (i < size) {
    atomicAdd(&(histo[buffer[i]]), 1);
    i += stride;
  }
}

__global__ void histo_kernel_shared(unsigned char *buffer, long size,
                                    unsigned int *histo) {
  __shared__ unsigned int private_histo[256];
  if (threadIdx.x < 256)
    private_histo[threadIdx.x] = 0;
  __syncthreads();

  int i = threadIdx.x + blockIdx.x * blockDim.x;
  // stride is total number of threads
  int stride = blockDim.x * gridDim.x;
  while (i < size) {
    atomicAdd(&(private_histo[buffer[i]]), 1);
    i += stride;
  }
  __syncthreads();
  if (threadIdx.x < 256)
    atomicAdd(&(histo[threadIdx.x]), private_histo[threadIdx.x]);
}

unsigned int *CPUHistogram(unsigned char *buffer, int size) {
  unsigned int *histo = (unsigned int *)malloc(sizeof(unsigned int) * 256);
  for (int i = 0; i < 256; i++)
    histo[i] = 0;

  for (int i = 0; i < size; i++)
    histo[buffer[i]]++;

  return histo;
}

void print20Elements(unsigned int *M, int width) {
  if (width < 20) {
    return;
  }
  for (int i = 0; i < 20; ++i) {
    printf("%d ", M[i]);
  }
  printf("\n");
}
void print20Elements(unsigned char *M, int width) {
  if (width < 20) {
    return;
  }
  for (int i = 0; i < 20; ++i) {
    printf("%d ", M[i]);
  }
  printf("\n");
}
void verify(unsigned int *arr1, unsigned int *arr2, int width) {
  for (int i = 0; i < width; ++i) {
    if (arr1[i] != arr2[i]) {
      printf("Failed at index %d!\n", i);
      printf("Arr1 val %d, Arr2 val %d!\n", arr1[i], arr2[i]);
      return;
    }
  }
  printf("Test PASSED\n");
}
// Make this bring back a unique_ptr later
unsigned char *createInitializedList(int N) {
  unsigned char *A =
      (unsigned char *)malloc(sizeof(unsigned char) * N); // N is the size
  int init = 1325;
  for (int i = 0; i < N; i++) {
    init = 3125 * init % 65537;
    A[i] = init % 256;
  }
  return A;
}
// Make this a return unique_ptr later
unsigned char *allocateAndReturnUnsignedCharCudaMem(int N) {
  unsigned char *unsignedCharPtr;
  cudaMalloc((void **)&unsignedCharPtr, sizeof(unsigned char) * N);
  return unsignedCharPtr;
}
unsigned int *allocateAndReturnUnsignedIntCudaMem(int N) {
  unsigned int *unsignedIntPtr;
  cudaMalloc((void **)&unsignedIntPtr, sizeof(unsigned int) * N);
  return unsignedIntPtr;
}

int promptListSize() {
  char c = 'x';
  int length;
  while (c != 'y' && c != 'n') {
    std::cout << "Would you like to input factored length (NxM)? [y/n] ";
    std::cin >> c;
  }
  if (c == 'y') {
    int width, height;
    std::cout << "Input width: ";
    std::cin >> width;
    std::cout << "Input height: ";
    std::cin >> height;
    length = width * height;
    std::cout << "Length will be " << length << "\n";
  } else if (c == 'n') {
    std::cout << "Input length: ";
    std::cin >> length;
  }
  return length;
}

void printAndTimeGPU(unsigned char *buffer_d, unsigned int *histogram_d,
                     int gridSize, int threadBlockSize, int N,
                     bool withSharedMem) {
  CudaTimedEvents cudaTimedEvent;
  // Start Timing on execution
  if (withSharedMem) {
    cudaTimedEvent.startTimer();
    histo_kernel_shared<<<gridSize, threadBlockSize>>>(buffer_d, N,
                                                       histogram_d);
    cudaDeviceSynchronize();
    cudaTimedEvent.stopTimer();
    cudaTimedEvent.printTime();
  } else {
    cudaTimedEvent.startTimer();
    histo_kernel<<<gridSize, threadBlockSize>>>(buffer_d, N, histogram_d);
    cudaDeviceSynchronize();
    cudaTimedEvent.stopTimer();
    cudaTimedEvent.printTime();
  }
}

unsigned int *printAndTimeCPU(unsigned char *input, int N) {

  HostTimedEvents cpuTimedEvent;
  cpuTimedEvent.startTimer();
  unsigned int *result = CPUHistogram(input, N);
  cpuTimedEvent.stopTimer();
  cpuTimedEvent.printTime();
  return result;
}
bool promptSharedMem() {
  char c = 'x';
  while (c != 'y' && c != 'n') {
    std::cout << "Would you like the shared memory kernel? [y/n] ";
    std::cin >> c;
  }
  return c == 'y';
}
int promptThreadBlockSize() {
  unsigned int threadBlockSize;
  std::cout << "Thread Block Size: ";
  std::cin >> threadBlockSize;
  return threadBlockSize;
}
int main() {
  int threadBlockSize = promptThreadBlockSize();
  bool withSharedMem = promptSharedMem();
  int N = promptListSize();
  int gridSize = std::ceil(static_cast<double>(N) / (threadBlockSize));

  unsigned int *cuda_histogram =
      (unsigned int *)malloc(sizeof(unsigned int) * 256);
  unsigned char *buffer = createInitializedList(N);
  printf("Current Input\n");
  print20Elements(buffer, N);

  unsigned char *buffer_d = allocateAndReturnUnsignedCharCudaMem(N);
  unsigned int *histogram_d = allocateAndReturnUnsignedIntCudaMem(256);
  printf("Thread Block Size: %d\n", threadBlockSize);
  printf("Initial Grid Size: %d\n", gridSize);

  unsigned int *cpuHistogram = printAndTimeCPU(buffer, N);

  cudaMemcpy(buffer_d, buffer, sizeof(unsigned char) * N,
             cudaMemcpyHostToDevice);

  printAndTimeGPU(buffer_d, histogram_d, gridSize, threadBlockSize, N,
                  withSharedMem);
  cudaMemcpy(cuda_histogram, histogram_d, sizeof(unsigned int) * 256,
             cudaMemcpyDeviceToHost);

  printf("GPU Output\n");
  print20Elements(cuda_histogram, 256);

  printf("CPU Output\n");
  print20Elements(cpuHistogram, 256);

  verify(cpuHistogram, cuda_histogram, 256);

  cudaFree(buffer_d);
  cudaFree(histogram_d);

  free(cpuHistogram);
  free(buffer);
}
