// SPDX-License-Identifier: MIT
// Throughput benchmark of google/carfac C++ at 48 kHz: 1 s chunks with state carried, NAP only.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>
#include <atomic>
#include "carfac.h"

static double run_one(int seconds, int seed, int* nch, float* sink) {
  const float fs = 48000.f;
  CARParams car; IHCParams ihc; AGCParams agc;
  CARFAC cf(1, fs, car, ihc, agc);
  *nch = cf.num_channels();
  std::mt19937 rng(seed); std::normal_distribution<float> n(0.f, 0.05f);
  ArrayXX chunk(1, (int)fs);
  CARFACOutput out(true, false, false, false);
  double acc = 0;
  auto t0 = std::chrono::steady_clock::now();
  for (int s = 0; s < seconds; ++s) {
    for (int i = 0; i < (int)fs; ++i) chunk(0, i) = n(rng);
    cf.RunSegment(chunk, false, &out);
    acc += out.nap()[0](0, 0);
  }
  auto t1 = std::chrono::steady_clock::now();
  *sink = (float)acc;
  return std::chrono::duration<double>(t1 - t0).count();
}

int main(int argc, char** argv) {
  int threads = argc > 1 ? atoi(argv[1]) : 1;
  int seconds = argc > 2 ? atoi(argv[2]) : 20;
  std::vector<double> wall(threads); std::vector<float> sink(threads); int nch = 0;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> ts;
  for (int t = 0; t < threads; ++t) ts.emplace_back([&, t] { int c; wall[t] = run_one(seconds, t, &c, &sink[t]); if (t == 0) nch = c; });
  for (auto& th : ts) th.join();
  double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double audio = (double)threads * seconds;
  printf("threads=%d channels=%d audio_s=%.0f wall_s=%.2f  x_realtime_total=%.1f  x_realtime_per_thread=%.1f\n",
         threads, nch, audio, total, audio / total, seconds / wall[0]);
  return 0;
}
