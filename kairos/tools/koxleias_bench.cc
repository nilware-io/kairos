// SPDX-License-Identifier: MIT
// Throughput of the full Υ7Α streaming cochlea at 48 kHz: womb lowpass ->
// CARFAC v3 (CAR + two-cap IHC + 3-class synapse -> AGC) -> 4 ms bins, via the
// C ABI of kairos/koxleias. One independent cochlea per thread, white noise
// (pre-generated, not timed), state carried across blocks.
// Build: kairos/tools/koxleias_bench.sh. Run under `heavy`.
// Usage: koxleias_bench THREADS SECONDS BLOCK SYN(0/1) LOWPASS_HZ(0=off) [GRID_MS]
#include <sys/resource.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

#include "carfac_v3.h"
#include "kairos_koxleias.h"

static double run_one(int seconds, int block, int syn, double lp_hz,
                      double grid_ms, int seed, int* nch, double* sink) {
  const double fs = 48000;
  kc::Params params;
  params.do_syn = syn;
  kc_koxleias* h = kc_create(fs, grid_ms, &params, 0);
  if (!h) { fprintf(stderr, "%s\n", kc_last_error()); exit(1); }
  if (lp_hz > 0) {  // 4th-order Butterworth, same design as upsilon7alpha_koxleias.py
    double sos[12];
    double w0 = 2 * M_PI * lp_hz / fs, cw = cos(w0), sw = sin(w0);
    for (int k = 1; k <= 2; ++k) {
      double q = 1 / (2 * cos(M_PI * (2 * k - 1) / 8)), al = sw / (2 * q);
      double* r = sos + 6 * (k - 1);
      r[0] = (1 - cw) / 2; r[1] = 1 - cw; r[2] = (1 - cw) / 2;
      r[3] = 1 + al; r[4] = -2 * cw; r[5] = 1 - al;
    }
    kc_set_prefilter(h, sos, 2);
  }
  *nch = kc_num_channels(h);
  const int width = kc_num_channels(h) * kc_num_classes(h);
  std::mt19937 rng(seed);
  std::normal_distribution<float> n(0.f, 0.05f);
  std::vector<float> audio(48000);
  for (auto& v : audio) v = n(rng);
  std::vector<float> out((size_t)(kc_bins_for(h, block) + 1) * width);
  double acc = 0;
  long total = (long)seconds * 48000, done = 0;
  auto t0 = std::chrono::steady_clock::now();
  while (done < total) {
    long off = done % 48000;
    long m = block;
    if (m > 48000 - off) m = 48000 - off;
    if (m > total - done) m = total - done;
    long nb = kc_process(h, audio.data() + off, m, out.data(), nullptr,
                         (long)(out.size() / width));
    if (nb > 0) acc += out[0];
    done += m;
  }
  auto t1 = std::chrono::steady_clock::now();
  *sink = acc;
  kc_destroy(h);
  return std::chrono::duration<double>(t1 - t0).count();
}

int main(int argc, char** argv) {
  int threads = argc > 1 ? atoi(argv[1]) : 1;
  int seconds = argc > 2 ? atoi(argv[2]) : 20;
  int block = argc > 3 ? atoi(argv[3]) : 48000;
  int syn = argc > 4 ? atoi(argv[4]) : 1;
  double lp = argc > 5 ? atof(argv[5]) : 0;
  double grid = argc > 6 ? atof(argv[6]) : 4.0;
  std::vector<double> wall(threads), sink(threads);
  int nch = 0;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> ts;
  for (int t = 0; t < threads; ++t)
    ts.emplace_back([&, t] {
      int c;
      wall[t] = run_one(seconds, block, syn, lp, grid, t, &c, &sink[t]);
      if (t == 0) nch = c;
    });
  for (auto& th : ts) th.join();
  double total = std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - t0).count();
  double audio = (double)threads * seconds, mean_wall = 0;
  for (double w : wall) mean_wall += w / threads;
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  printf("real=%d threads=%d channels=%d block=%d syn=%d lowpass=%g grid_ms=%g "
         "audio_s=%.0f wall_s=%.2f x_rt_total=%.1f x_rt_per_thread=%.1f "
         "rtf_per_thread=%.4f peak_rss_mb=%.1f\n",
         (int)(kc_real_size() * 8), threads, nch, block, syn, lp, grid, audio,
         total, audio / total, seconds / mean_wall, mean_wall / seconds,
         ru.ru_maxrss / 1024.0);
  return 0;
}
