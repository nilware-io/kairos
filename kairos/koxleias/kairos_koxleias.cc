// SPDX-License-Identifier: MIT
// KAIROS Υ7Α streaming cochlea: prefilter, binning and the C ABI around the
// CARFAC v3 port (carfac_v3.h, Apache-2.0). See kairos_koxleias.h.
#include "kairos_koxleias.h"

#include <cmath>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <exception>
#include <string>
#include <vector>

#include "carfac_v3.h"

#ifndef KC_REAL
#define KC_REAL float
#endif
typedef KC_REAL Real;

namespace {
thread_local std::string g_error;

struct Biquad {
  double b0, b1, b2, a1, a2;  // normalised by a0
  double s1 = 0, s2 = 0;      // transposed direct form II state
  inline double Step(double v) {
    const double y = b0 * v + s1;
    s1 = b1 * v - a1 * y + s2;
    s2 = b2 * v - a2 * y;
    return y;
  }
};

// Prefilter warm-up history: when the coefficients change, the new filter
// is run from zero state over the last kWarmupMs of raw input, so its state
// is that of a filter that always had the new coefficients (exact if fewer
// samples than that have arrived since the last create/reset; otherwise the
// truncation error decays like the filter's impulse response: < 1e-20 for a
// 500 Hz 4th-order Butterworth, whose slowest pole has a 0.83 ms time
// constant). Carrying TDF-II state across a coefficient jump would instead
// give a transient up to ~40x the signal RMS (20 kHz -> 500 Hz).
constexpr double kWarmupMs = 40.0;
}  // namespace

struct kc_koxleias {
  kc::CarfacV3<Real> model;
  int bin = 0, n_ch = 0, n_cls = 0, width = 0;
  bool centroid = false;
  long pos = 0;  // samples already in the open bin
  std::vector<Real> frame;
  std::vector<double> acc, acc_t;  // sums and time-weighted sums of the bin
  std::vector<Biquad> pre;
  std::vector<float> hist;  // ring buffer of the last raw input samples
  long hist_pos = 0, hist_n = 0;
  kc_koxleias(const kc::Params& p, double fs) : model(p, fs) {}
};

extern "C" {

int kc_params_size(void) { return (int)sizeof(kc::Params); }
int kc_real_size(void) { return (int)sizeof(Real); }
void kc_default_params(void* params) { *(kc::Params*)params = kc::Params(); }
const char* kc_last_error(void) { return g_error.c_str(); }

kc_koxleias* kc_create(double fs, double grid_ms, const void* params,
                      int flags) {
  try {
    kc::Params p;
    if (params) p = *(const kc::Params*)params;
    // The bin must be a whole number of samples: time constants are defined
    // in ms, and a rounded bin would drift against label time (44.1 kHz,
    // 1 ms -> 44 samples = 0.9977 ms).
    const double exact = grid_ms * fs / 1000.0;
    long bin = std::lround(exact);
    if (!(fs > 0) || bin < 1)
      throw std::runtime_error("bad fs or grid_ms");
    if (std::fabs(exact - (double)bin) > 1e-9 * exact)
      throw std::runtime_error("grid_ms * fs / 1000 is not a whole number of samples");
    kc_koxleias* h = new kc_koxleias(p, fs);
    h->bin = (int)bin;
    h->n_ch = h->model.n_ch();
    h->n_cls = p.do_syn ? kc::kClasses : 1;
    h->width = h->n_ch * h->n_cls;
    h->centroid = (flags & KC_CENTROID) != 0;
    h->frame.assign(h->width, Real(0));
    h->acc.assign(h->width, 0.0);
    h->acc_t.assign(h->width, 0.0);
    h->hist.assign((size_t)std::max(1L, std::lround(kWarmupMs * fs / 1000.0)), 0.f);
    return h;
  } catch (const std::exception& e) {
    g_error = e.what();
    return nullptr;
  }
}

void kc_destroy(kc_koxleias* h) { delete h; }

void kc_reset(kc_koxleias* h) {
  h->model.Reset();
  h->pos = 0;
  std::fill(h->acc.begin(), h->acc.end(), 0.0);
  std::fill(h->acc_t.begin(), h->acc_t.end(), 0.0);
  for (auto& b : h->pre) b.s1 = b.s2 = 0;
  h->hist_pos = h->hist_n = 0;
}

int kc_num_channels(const kc_koxleias* h) { return h->n_ch; }
int kc_num_classes(const kc_koxleias* h) { return h->n_cls; }
int kc_bin_samples(const kc_koxleias* h) { return h->bin; }
long kc_pending_samples(const kc_koxleias* h) { return h->pos; }
void kc_pole_freqs(const kc_koxleias* h, float* out) {
  const auto& pf = h->model.pole_freqs();
  std::memcpy(out, pf.data(), pf.size() * sizeof(float));
}

int kc_set_prefilter(kc_koxleias* h, const double* sos, int n_sections) {
  if (n_sections < 0) return -1;
  std::vector<Biquad> nb(n_sections);
  for (int i = 0; i < n_sections; ++i) {
    const double* r = sos + 6 * i;
    if (r[3] == 0) return -1;
    nb[i].b0 = r[0] / r[3]; nb[i].b1 = r[1] / r[3]; nb[i].b2 = r[2] / r[3];
    nb[i].a1 = r[4] / r[3]; nb[i].a2 = r[5] / r[3];
  }
  bool same = nb.size() == h->pre.size();
  for (size_t i = 0; same && i < nb.size(); ++i)
    same = nb[i].b0 == h->pre[i].b0 && nb[i].b1 == h->pre[i].b1 &&
           nb[i].b2 == h->pre[i].b2 && nb[i].a1 == h->pre[i].a1 &&
           nb[i].a2 == h->pre[i].a2;
  if (same) return 0;  // unchanged: keep the running state
  // Warm-up: run the new filter over the history, oldest sample first.
  const long H = (long)h->hist.size();
  long j = (h->hist_pos - h->hist_n + H) % H;
  for (long k = 0; k < h->hist_n; ++k, j = (j + 1) % H) {
    double v = h->hist[j];
    for (auto& b : nb) v = b.Step(v);
  }
  h->pre.swap(nb);
  return 0;
}

long kc_bins_for(const kc_koxleias* h, long n) { return (h->pos + n) / h->bin; }

long kc_process(kc_koxleias* h, const float* x, long n, float* out,
                float* centroid, long max_bins) {
  if (kc_bins_for(h, n) > max_bins) return -1;
  const int w = h->width, B = h->bin;
  // The time-weighted sums run whenever the centroid flag is set, so the
  // centroid of a bin is right even if some calls pass centroid = NULL.
  const bool track_c = h->centroid;
  const bool want_c = track_c && centroid;
  float* hist = h->hist.data();
  const long H = (long)h->hist.size();
  Real* fr = h->frame.data();
  double* acc = h->acc.data();
  double* acc_t = h->acc_t.data();
  long nb = 0;
  for (long i = 0; i < n; ++i) {
    double v = x[i];
    hist[h->hist_pos] = x[i];
    if (++h->hist_pos == H) h->hist_pos = 0;
    if (h->hist_n < H) ++h->hist_n;
    for (auto& b : h->pre) v = b.Step(v);  // transposed direct form II
    h->model.Step(Real(v), fr);
    for (int j = 0; j < w; ++j) acc[j] += fr[j];
    if (track_c) {
      const double t = h->pos + 0.5;
      for (int j = 0; j < w; ++j) acc_t[j] += t * fr[j];
    }
    if (++h->pos == B) {
      // The model's frame is class-major; the output is channel-major.
      const int nc = h->n_ch, nk = h->n_cls;
      float* o = out + nb * w;
      for (int k = 0; k < nk; ++k)
        for (int c = 0; c < nc; ++c) o[c * nk + k] = (float)acc[k * nc + c];
      if (want_c) {
        float* oc = centroid + nb * w;
        for (int k = 0; k < nk; ++k)
          for (int c = 0; c < nc; ++c) {
            const int j = k * nc + c;
            oc[c * nk + k] =
                acc[j] > 0 ? (float)(acc_t[j] / (acc[j] * B)) : 0.5f;
          }
      }
      if (track_c) std::fill(h->acc_t.begin(), h->acc_t.end(), 0.0);
      std::fill(h->acc.begin(), h->acc.end(), 0.0);
      h->pos = 0;
      ++nb;
    }
  }
  return nb;
}

}  // extern "C"
