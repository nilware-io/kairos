// SPDX-License-Identifier: MIT
// KAIROS Υ7Α streaming cochlea: C ABI (loaded from Python with ctypes).
//
// Pipeline per input sample: optional causal prefilter (cascade of biquads,
// used for the "womb" lowpass) -> CARFAC v3 (CAR + two-cap IHC + 3-class IHC
// synapse driving the AGC; carfac_v3.h) -> per-bin sums.
//
// Output (do_syn = 1): for every completed bin of B = grid_ms*fs/1000 samples
// (kc_create fails unless this is a whole number), n_ch * 3 floats,
// channel-major ([ch][class], classes = high,
// medium, low spontaneous rate): the expected number of spikes of that
// channel's fibre group in the bin (sum over the bin of n_fibers * firing
// probability per sample). Bin k covers input samples [k*B, (k+1)*B) counted
// from the last create/reset, so it depends only on past audio.
// Optional (flag KC_CENTROID): per bin and channel/class, the rate-weighted
// mean position of the spikes inside the bin, in [0, 1] (0.5 = flat), for
// sub-bin timing. With do_syn = 0 the output is the binned IHC output, n_ch
// values per bin (used only for the synapse-overhead benchmark).
// Per-sample rates are never returned or stored.
//
// State (filters, IHC, synapse, AGC, partially filled bin) persists between
// kc_process calls, so any chunking gives the same bins as one call.
// kc_reset returns to rest and discards the open (partially filled) bin, so
// a caller that resets at clip boundaries should feed whole bins per clip.
#ifndef KAIROS_KOXLEIAS_H
#define KAIROS_KOXLEIAS_H

#ifdef __cplusplus
extern "C" {
#endif

#define KC_CENTROID 1

typedef struct kc_koxleias kc_koxleias;

// Size in bytes of the parameter struct (kc::Params in carfac_v3.h); the
// Python binding checks it against its mirror of the layout.
int kc_params_size(void);
// Size in bytes of the model's floating-point type (4 or 8).
int kc_real_size(void);
// Fills *params (kc::Params) with the defaults of the NumPy reference.
void kc_default_params(void* params);

// params may be NULL (defaults). Returns NULL on error (message in
// kc_last_error()), also when grid_ms*fs/1000 is not a whole number.
kc_koxleias* kc_create(double fs, double grid_ms, const void* params, int flags);
const char* kc_last_error(void);
void kc_destroy(kc_koxleias* h);
void kc_reset(kc_koxleias* h);

int kc_num_channels(const kc_koxleias* h);
int kc_num_classes(const kc_koxleias* h);  // 3 with synapse, 1 without
int kc_bin_samples(const kc_koxleias* h);
long kc_pending_samples(const kc_koxleias* h);  // samples in the open bin
void kc_pole_freqs(const kc_koxleias* h, float* out);  // n_ch values, Hz

// Prefilter: n_sections biquads, each row b0 b1 b2 a0 a1 a2 (a0 != 0).
// n_sections = 0 bypasses it (identity). Setting the same coefficients again
// keeps the running state. New coefficients (including bypass -> filter) are
// warm-started: the new filter is run from zero state over the last 40 ms of
// raw input (all of it, if less has arrived since create/reset), so the
// output after the change is the input filtered as if the filter had always
// had the new coefficients. No transient at a cutoff jump (TDF-II state
// carried across a 20 kHz -> 500 Hz jump would give ~40x the signal RMS).
int kc_set_prefilter(kc_koxleias* h, const double* sos, int n_sections);

// Number of bins that n more samples will complete.
long kc_bins_for(const kc_koxleias* h, long n);
// Processes n samples. Writes the completed bins to out (bins * n_ch *
// classes floats) and, if KC_CENTROID was given and centroid != NULL, the
// centroids likewise (the centroid sums run whenever KC_CENTROID is set, so
// passing NULL for some calls does not corrupt later centroids). Returns the number of bins written, or -1 if max_bins
// is smaller than kc_bins_for(h, n) (nothing is processed then).
long kc_process(kc_koxleias* h, const float* x, long n, float* out,
                float* centroid, long max_bins);

#ifdef __cplusplus
}
#endif

#endif  // KAIROS_KOXLEIAS_H
