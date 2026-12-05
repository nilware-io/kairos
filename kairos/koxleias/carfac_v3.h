// Copyright 2012 The CARFAC Authors. All Rights Reserved.
// Author: Richard F. Lyon
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// MODIFIED FILE (KAIROS project, 2026-12-05). This is a C++ translation of
// the NumPy reference python/src/carfac/np/carfac.py of google/carfac at
// commit 80765d9732ba2752bdc1774bd4fe996523a47ad0 (the 'two_cap_with_syn'
// v3 model: CAR + two-capacitor IHC + 3-class IHC synapse whose output
// drives the AGC). Changes relative to the source:
//   - one ear only (no binaural cross-coupling), closed loop, non-linear CAR,
//     ripple (no delay buffer) CAR update;
//   - plain loops over channels, templated on the floating-point type T
//     (float for speed, double for equivalence tests);
//   - the per-sample firings (n_fibers * firing_probs, expected spikes per
//     sample per channel and class) are exposed to the caller instead of
//     being discarded as in run_segment;
//   - structure (state/coeff split, per-sample step order) follows
//     cpp/ear.cc of the same commit. The C++ reference itself implements an
//     older IHC (v2 two-cap chain + AC coupler in the IHC, exact stage gain)
//     and has no synapse, so it is not reused verbatim.
// See kairos/koxleias/NOTICE.

#ifndef KAIROS_KOXLEIAS_CARFAC_V3_H
#define KAIROS_KOXLEIAS_CARFAC_V3_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace kc {

constexpr int kClasses = 3;
constexpr int kMaxAgcStages = 8;

// Parameters (defaults are those of carfac.py CarParams, IhcTwoCapParams,
// IhcSynParams(do_syn=True), AgcParams). Kept as doubles; the model runs in T.
struct Params {
  // CarParams
  double velocity_scale = 0.1;
  double v_offset = 0.04;
  double min_zeta = 0.10;
  double max_zeta = 0.35;
  double first_pole_theta = 0.85 * M_PI;
  double zero_ratio = 1.4142135623730951;  // sqrt(2)
  double high_f_damping_compression = 0.5;
  double erb_per_step = 0.5;
  double min_pole_hz = 30;
  double erb_break_freq = 165.3;
  double erb_q = 1000 / (24.7 * 4.37);
  double ac_corner_hz = 20;
  double high_f_factor = 0.0;
  // IhcTwoCapParams
  double ihc_tau_lpf = 0.000080;
  double ihc_tau1_out = 0.000500;
  double ihc_tau1_in = 0.000200;
  double ihc_tau2_out = 0.001;
  double ihc_tau2_in = 0.010;
  // IhcSynParams
  int do_syn = 1;
  double syn_n_fibers[kClasses] = {500, 350, 250};  // [50, 35, 25] * 10 IHCs
  double syn_spont_rates[kClasses] = {50, 6, 1};
  double syn_sat_rate = 200.0;
  double syn_sat_reservoir = 0.2;
  double syn_v_width = 0.02;
  double syn_tau_lpf = 0.000080;
  double syn_reservoir_tau = 0.02;
  double syn_agc_weights[kClasses] = {1.2 / 22050 / 10, 1.2 / 22050 / 10,
                                      1.2 / 22050 / 10};
  // AgcParams
  int agc_n_stages = 4;
  double agc_time_constants[kMaxAgcStages] = {0.002, 0.008, 0.032, 0.128};
  double agc_stage_gain = 2;
  int agc_decimation[kMaxAgcStages] = {8, 2, 2, 2};
  double agc1_scales[kMaxAgcStages] = {1.0, 1.4142135623730951, 2.0,
                                       2.8284271247461903};
  double agc2_scales[kMaxAgcStages] = {1.65, 1.65 * 1.4142135623730951,
                                       1.65 * 2.0, 1.65 * 2.8284271247461903};
};

inline double hz_to_erb(double cf, double brk, double q) {
  return (brk + cf) / q;
}

inline double ihc_detect(double x) {
  double z = x + 0.175;
  if (z < 0) z = 0;
  return z * z * z / (z * z * z + z * z + 0.1);
}

template <class T>
inline T ihc_detect_t(T x) {
  T z = x + T(0.175);
  z = z > T(0) ? z : T(0);
  T z2 = z * z, z3 = z2 * z;
  return z3 / (z3 + z2 + T(0.1));
}

// Pole frequencies exactly as design_carfac: float64 recursion stored into a
// float32 array.
inline std::vector<float> design_pole_freqs(const Params& p, double fs) {
  std::vector<float> pf;
  double pole_hz = p.first_pole_theta * fs / (2 * M_PI);
  while (pole_hz > p.min_pole_hz) {
    pf.push_back((float)pole_hz);
    double high_f_chan = 1.0 - p.high_f_factor * (pole_hz / fs) * (pole_hz / fs);
    pole_hz = pole_hz - high_f_chan * p.erb_per_step *
                            hz_to_erb(pole_hz, p.erb_break_freq, p.erb_q);
  }
  return pf;
}

template <class T>
struct AgcStage {
  // coeffs
  int decimation = 1;
  double epsilon = 0, stage_gain = 0;
  int n_taps = 3, iterations = 1;
  double fir[3] = {0, 1, 0};
  // state
  int decim_phase = 0;
  std::vector<T> memory, accum;
};

template <class T>
class CarfacV3 {
 public:
  CarfacV3(const Params& p, double fs) : p_(p), fs_(fs) { Design(); Reset(); }

  int n_ch() const { return n_; }
  const std::vector<float>& pole_freqs() const { return pole_freqs_; }
  int do_syn() const { return p_.do_syn; }

  void Reset() {
    std::fill(z1_.begin(), z1_.end(), T(0));
    std::fill(z2_.begin(), z2_.end(), T(0));
    std::fill(za_.begin(), za_.end(), T(0));
    zb_ = zr_;
    std::fill(dzb_.begin(), dzb_.end(), T(0));
    std::fill(zy_.begin(), zy_.end(), T(0));
    g_ = g0_;
    std::fill(dg_.begin(), dg_.end(), T(0));
    std::fill(ac_.begin(), ac_.end(), T(0));
    std::fill(cap1_.begin(), cap1_.end(), T(rest_cap1_));
    std::fill(cap2_.begin(), cap2_.end(), T(rest_cap2_));
    std::fill(lpf1_.begin(), lpf1_.end(), T(rest_output_));
    for (int c = 0; c < n_; ++c)
      for (int k = 0; k < kClasses; ++k) {
        res_[k * n_ + c] = res_init_[k * n_ + c];
        slpf_[k * n_ + c] = spont_p_[k * n_ + c];
      }
    for (auto& s : agc_) {
      s.decim_phase = 0;
      std::fill(s.memory.begin(), s.memory.end(), T(0));
      std::fill(s.accum.begin(), s.accum.end(), T(0));
    }
  }

  // One sample. Writes per-channel output into `out`:
  //   do_syn: firings[3 * n_ch] (expected spikes per sample, class-major:
  //           firings[k * n_ch + c]);
  //   else:   ihc_out[n_ch].
  void Step(T x, T* out) {
    CarStep(x);
    IhcStep();
    T* agc_in = nap_.data();
    if (p_.do_syn) {
      SynStep(out);
    } else {
      for (int c = 0; c < n_; ++c) out[c] = ihc_out_[c];
      for (int c = 0; c < n_; ++c) nap_[c] = ihc_out_[c];
    }
    for (int c = 0; c < n_; ++c) agc_in[c] *= T(detect_scale_);
    if (AgcRecurse(0, agc_in)) CloseAgcLoop();
  }

 private:
  void Design() {
    const Params& p = p_;
    const double fs = fs_;
    pole_freqs_ = design_pole_freqs(p, fs);
    n_ = (int)pole_freqs_.size();
    const int n = n_;
    if (n < 5) throw std::runtime_error("too few channels");
    auto vec = [n](std::vector<T>& v) { v.assign(n, T(0)); };
    // ---- CAR (design_filters)
    vs_ = T(p.velocity_scale);
    voff_ = T(p.v_offset);
    ac_coeff_ = T(2 * M_PI * p.ac_corner_hz / fs);
    vec(r1_); vec(a0_); vec(c0_); vec(h_); vec(g0_); vec(ga_); vec(gb_);
    vec(gc_); vec(zr_); vec(ohc_health_);
    std::vector<double> r1d(n), a0d(n), c0d(n), hd(n), zrd(n);
    double f = p.zero_ratio * p.zero_ratio - 1;
    for (int c = 0; c < n; ++c) {
      double pf = pole_freqs_[c];
      double theta = pf * (2 * M_PI / fs);
      c0d[c] = std::sin(theta);
      a0d[c] = std::cos(theta);
      double ff = p.high_f_damping_compression, x = theta / M_PI;
      double zr = M_PI * (x - ff * x * x * x);
      r1d[c] = 1 - zr * p.max_zeta;
      double min_zetas =
          p.min_zeta +
          0.25 * (hz_to_erb(pf, p.erb_break_freq, p.erb_q) / pf - p.min_zeta);
      zrd[c] = zr * (p.max_zeta - min_zetas);
      hd[c] = c0d[c] * f;
    }
    auto stage_g = [&](int c, double und) {
      double r = r1d[c] + zrd[c] * und;
      return (1 - 2 * r * a0d[c] + r * r) /
             (1 - 2 * r * a0d[c] + hd[c] * r * c0d[c] + r * r);
    };
    for (int c = 0; c < n; ++c) {
      double g0 = stage_g(c, 0), g1 = stage_g(c, 1), gh = stage_g(c, 0.5);
      r1_[c] = T(r1d[c]); a0_[c] = T(a0d[c]); c0_[c] = T(c0d[c]);
      h_[c] = T(hd[c]); zr_[c] = T(zrd[c]);
      ga_[c] = T(2 * (g0 + g1 - 2 * gh));
      gb_[c] = T(4 * gh - 3 * g0 - g1);
      gc_[c] = T(g0);
      ohc_health_[c] = T(1);
      g0_[c] = T(stage_g(c, 1.0));
    }
    vec(z1_); vec(z2_); vec(za_); vec(zb_); vec(dzb_); vec(zy_); vec(g_);
    vec(dg_); vec(ac_); vec(bm_); vec(z1n_);
    // ---- IHC two_cap (design_ihc)
    {
      double g1_max = ihc_detect(10);
      double r1min = 1 / g1_max;
      double c1 = p.ihc_tau1_out * g1_max;
      double r1 = p.ihc_tau1_in / c1;
      double g10 = ihc_detect(0);
      double r10 = 1 / g10;
      double rest_current1 = 1 / (r1 + r10);
      double cap1_voltage = 1 - rest_current1 * r1;
      double max_vrecep = r1 / (r1min + r1);
      double g2max = max_vrecep;
      double r2min = 1 / g2max;
      double c2 = p.ihc_tau2_out * g2max;
      double r2 = p.ihc_tau2_in / c2;
      double saturation_current2 = 1 / (2 * r2min + r2);
      double rest_vrecep = r1 * rest_current1;
      double g20 = rest_vrecep;
      double r20 = 1 / g20;
      double rest_current2 = 1 / (r2 + r20);
      double cap2_voltage = 1 - rest_current2 * r2;
      ihc_lpf_ = 1 - std::exp(-1 / (p.ihc_tau_lpf * fs));
      out1_rate_ = r1min / (p.ihc_tau1_out * fs);
      in1_rate_ = 1 / (p.ihc_tau1_in * fs);
      out2_rate_ = r2min / (p.ihc_tau2_out * fs);
      in2_rate_ = 1 / (p.ihc_tau2_in * fs);
      output_gain_ = 1 / (saturation_current2 - rest_current2);
      rest_output_ = rest_current2 / (saturation_current2 - rest_current2);
      rest_cap2_ = cap2_voltage;
      rest_cap1_ = cap1_voltage;
    }
    vec(cap1_); vec(cap2_); vec(lpf1_); vec(ihc_out_); vec(vrecep_);
    vec(nap_);
    // ---- Synapse (design_ihc_syn + syn_solve_rest)
    {
      double p1 = p.syn_sat_rate / fs;
      double w1 = p.syn_sat_reservoir, q1 = 1 - w1, s1 = 0.5, rr1 = s1 * w1;
      a1_ = q1 / rr1;
      a2_ = p1 / rr1;
      for (int k = 0; k < kClasses; ++k) {
        double p0 = p.syn_spont_rates[k] / fs;
        double r0 = p0 / a2_, q0 = r0 * a1_, w0 = 1 - q0, s0 = r0 / w0;
        double offset = std::log((1 - s0) / s0);
        v_widths_[k] = p.syn_v_width;
        v_halfs_[k] = offset * p.syn_v_width;
        agc_w_[k] = fs * p.syn_agc_weights[k];
      }
      for (int k = 1; k < kClasses; ++k)
        if (v_widths_[k] != v_widths_[0]) equal_widths_ = false;
      res_coeff_ = 1 - std::exp(-1 / (p.syn_reservoir_tau * fs));
      syn_lpf_ = 1 - std::exp(-1 / (p.syn_tau_lpf * fs));
      n_fibers_.assign(n * kClasses, T(0));
      spont_p_.assign(n * kClasses, T(0));
      res_init_.assign(n * kClasses, T(0));
      spont_sub_.assign(n, T(0));
      res_.assign(n * kClasses, T(0));
      slpf_.assign(n * kClasses, T(0));
      syn_exp_.assign(n, T(0));
      for (int c = 0; c < n; ++c) {
        double sub = 0;
        for (int k = 0; k < kClasses; ++k) {
          double r = 1 / (1 + a1_ + std::exp(v_halfs_[k] / v_widths_[k]));
          double sp = a2_ * r;
          n_fibers_[k * n + c] = T(p.syn_n_fibers[k]);
          spont_p_[k * n + c] = T(sp);
          res_init_[k * n + c] = T(a1_ * r);
          sub += p.syn_n_fibers[k] * sp * agc_w_[k];
        }
        spont_sub_[c] = T(sub);
      }
    }
    // ---- AGC (design_agc)
    {
      const int ns = p.agc_n_stages;
      if (ns < 1 || ns > kMaxAgcStages) throw std::runtime_error("agc stages");
      agc_.assign(ns, AgcStage<T>());
      double decim = 1, total_dc_gain = 0;
      for (int s = 0; s < ns; ++s) {
        AgcStage<T>& st = agc_[s];
        st.decimation = p.agc_decimation[s];
        st.stage_gain = p.agc_stage_gain;
        double tau = p.agc_time_constants[s];
        decim *= p.agc_decimation[s];
        st.epsilon = 1 - std::exp(-decim / (tau * fs));
        double ntimes = tau * (fs / decim);
        double delay = (p.agc2_scales[s] - p.agc1_scales[s]) / ntimes;
        double spread_sq = (p.agc1_scales[s] * p.agc1_scales[s] +
                            p.agc2_scales[s] * p.agc2_scales[s]) / ntimes;
        int n_taps = 0, n_iter = 1;
        bool done = false;
        double fir[3] = {0, 1, 0};
        while (!done) {
          if (n_taps == 0) n_taps = 3;
          else if (n_taps == 3) n_taps = 5;
          else if (++n_iter > 16)
            throw std::runtime_error("Too many n_iterations in AGC design");
          double md = delay / n_iter, dv = spread_sq / n_iter;
          if (n_taps == 3) {
            double a = (dv + md * md - md) / 2, b = (dv + md * md + md) / 2;
            fir[0] = a; fir[1] = 1 - a - b; fir[2] = b;
            done = fir[1] >= 0.25;
          } else {
            double a = ((dv + md * md) * 2 / 5 - md * 2 / 3) / 2;
            double b = ((dv + md * md) * 2 / 5 + md * 2 / 3) / 2;
            fir[0] = a / 2; fir[1] = 1 - a - b; fir[2] = b / 2;
            done = fir[1] >= 0.15;
          }
        }
        st.n_taps = n_taps;
        st.iterations = n_iter;
        for (int i = 0; i < 3; ++i) st.fir[i] = fir[i];
        total_dc_gain += std::pow(p.agc_stage_gain, s);
        st.memory.assign(n, T(0));
        st.accum.assign(n, T(0));
      }
      detect_scale_ = 1 / total_dc_gain;
      vec(smooth_tmp_);
    }
  }

  void CarStep(T x) {
    const int n = n_;
    const T vs = vs_, voff = voff_, acc = ac_coeff_;
    T* __restrict g_m = g_.data();
    T* __restrict zb_m = zb_.data();
    T* __restrict za_m = za_.data();
    T* __restrict z1_m = z1_.data();
    T* __restrict z2_m = z2_.data();
    T* __restrict z1n = z1n_.data();
    T* __restrict zy = zy_.data();
    T* __restrict ac = ac_.data();
    T* __restrict bm = bm_.data();
    const T* __restrict dg = dg_.data();
    const T* __restrict dzb = dzb_.data();
    const T* __restrict r1 = r1_.data();
    const T* __restrict a0 = a0_.data();
    const T* __restrict c0 = c0_.data();
    const T* __restrict h = h_.data();
#pragma GCC ivdep
    for (int c = 0; c < n; ++c) {
      T g = g_m[c] + dg[c];
      T zb = zb_m[c] + dzb[c];
      T v = z2_m[c] - za_m[c];
      T u = v * vs + voff;
      T nlf = T(1) / (T(1) + u * u);
      T r = r1[c] + zb * nlf;
      za_m[c] = z2_m[c];
      T z1 = r * (a0[c] * z1_m[c] - c0[c] * z2_m[c]);
      T z2 = r * (c0[c] * z1_m[c] + a0[c] * z2_m[c]);
      z1n[c] = z1;
      z2_m[c] = z2;
      zb_m[c] = zb;
      g_m[c] = g;
      zy[c] = h[c] * z2;
    }
    // Ripple of the input-output path through the cascade (sequential).
    T in_out = x;
    for (int c = 0; c < n; ++c) {
      z1_m[c] = z1n[c] + in_out;
      in_out = g_m[c] * (in_out + zy[c]);
      zy[c] = in_out;
    }
    // AC coupling of the CAR output (carfac.py car_step).
#pragma GCC ivdep
    for (int c = 0; c < n; ++c) {
      T d = zy[c] - ac[c];
      ac[c] = ac[c] + acc * d;
      bm[c] = d;
    }
  }

  void IhcStep() {
    const T o1 = T(out1_rate_), i1 = T(in1_rate_), o2 = T(out2_rate_),
            i2 = T(in2_rate_), og = T(output_gain_), lc = T(ihc_lpf_),
            ro = T(rest_output_), rc1 = T(rest_cap1_);
    for (int c = 0; c < n_; ++c) {
      T cond = ihc_detect_t<T>(bm_[c]);
      T cap1 = cap1_[c];
      T rc = cond * cap1;
      cap1 = cap1 - rc * o1 + (T(1) - cap1) * i1;
      T rp = T(1) - cap1;
      T out = rp * cap2_[c];
      cap2_[c] = cap2_[c] - out * o2 + (T(1) - cap2_[c]) * i2;
      out = out * og;
      lpf1_[c] = lpf1_[c] + lc * (out - lpf1_[c]);
      ihc_out_[c] = lpf1_[c] - ro;
      cap1_[c] = cap1;
      vrecep_[c] = rc1 - cap1;
    }
  }

  // Synapse, class-major loops so they vectorise. exp(-x) with
  // x = (v - v_half) / v_width is split as exp(v_half/v_width) * exp(-v/v_width),
  // one exponential per channel when all classes share v_width (the default).
  void SynStep(T* firings) {
    const int n = n_;
    const T a1 = T(a1_), a2 = T(a2_), rc = T(res_coeff_), lc = T(syn_lpf_);
    T* e = syn_exp_.data();
    T* acc = nap_.data();
    for (int c = 0; c < n; ++c) acc[c] = -spont_sub_[c];
    for (int k = 0; k < kClasses; ++k) {
      const T iw = T(1.0 / v_widths_[k]), ck = T(std::exp(v_halfs_[k] / v_widths_[k]));
      const T aw = T(agc_w_[k]);
      if (k == 0 || !equal_widths_)
        for (int c = 0; c < n; ++c) e[c] = exp_t(-vrecep_[c] * iw);
      T* res = res_.data() + k * n;
      T* lpf = slpf_.data() + k * n;
      const T* nf = n_fibers_.data() + k * n;
      T* fo = firings + k * n;
#pragma GCC ivdep
      for (int c = 0; c < n; ++c) {
        T s = T(1) / (T(1) + ck * e[c]);
        T q = res[c];
        T r = (T(1) - q) * s;
        lpf[c] = lpf[c] + lc * (a2 * r - lpf[c]);
        T fr = nf[c] * lpf[c];
        fo[c] = fr;
        res[c] = q + rc * (a1 * r - q);
        acc[c] += fr * aw;
      }
    }
  }

  // exp: std::exp in double (equivalence builds); in float a branch-free
  // Cephes-style expf (range reduction + degree-6 polynomial, <= 2 ulp on
  // the range used here) that the compiler can vectorise.
  static inline double exp_t(double x) { return std::exp(x); }
  static inline float exp_t(float x) {
    x = std::min(std::max(x, -87.0f), 88.0f);
    // Round to nearest with the 1.5 * 2^23 trick (no -ffast-math, so kept).
    float fx = (x * 1.44269504088896341f + 12582912.0f) - 12582912.0f;
    float r = x - fx * 0.693359375f + fx * 2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    float y = p * r * r + r + 1.0f;
    float scale = __builtin_bit_cast(float, ((int32_t)fx + 127) << 23);
    return y * scale;
  }

  void SpatialSmooth(const AgcStage<T>& st, std::vector<T>& s) {
    const int n = n_;
    std::vector<T>& t = smooth_tmp_;
    const T f0 = T(st.fir[0]), f1 = T(st.fir[1]), f2 = T(st.fir[2]);
    for (int it = 0; it < st.iterations; ++it) {
      if (st.n_taps == 3) {
        // shift_right_one fills s[0], shift_left_one fills s[n-1].
        t[0] = f0 * s[0] + f1 * s[0] + f2 * s[1];
        for (int i = 1; i < n - 1; ++i)
          t[i] = f0 * s[i - 1] + f1 * s[i] + f2 * s[i + 1];
        t[n - 1] = f0 * s[n - 2] + f1 * s[n - 1] + f2 * s[n - 1];
      } else {
        // carfac.py shift_right_two: [s0, s1, s0, s1, ...];
        // shift_left_two: [..., s[n-1], s[n-2]].
        auto rt = [&](int i) { return i >= 2 ? s[i - 2] : s[i]; };
        auto r1 = [&](int i) { return i >= 1 ? s[i - 1] : s[0]; };
        auto l1 = [&](int i) { return i <= n - 2 ? s[i + 1] : s[n - 1]; };
        auto lt = [&](int i) {
          return i <= n - 3 ? s[i + 2] : (i == n - 2 ? s[n - 1] : s[n - 2]);
        };
        for (int i = 0; i < n; ++i)
          t[i] = f0 * (rt(i) + r1(i)) + f1 * s[i] + f2 * (l1(i) + lt(i));
      }
      s.swap(t);
    }
  }

  bool AgcRecurse(int stage, T* agc_in) {
    AgcStage<T>& st = agc_[stage];
    const int n = n_;
    st.decim_phase = (st.decim_phase + 1) % st.decimation;
    for (int c = 0; c < n; ++c) st.accum[c] += agc_in[c];
    if (st.decim_phase != 0) return false;
    // The decimated input of this stage lives in its own accumulator until
    // the accumulator is reset at the end of the update.
    const T inv = T(1.0 / st.decimation);
    for (int c = 0; c < n; ++c) st.accum[c] = st.accum[c] * inv;
    T* in = st.accum.data();
    if (stage < (int)agc_.size() - 1) {
      AgcRecurse(stage + 1, in);
      const T sg = T(st.stage_gain);
      const std::vector<T>& nxt = agc_[stage + 1].memory;
      for (int c = 0; c < n; ++c) in[c] = in[c] + sg * nxt[c];
    }
    const T eps = T(st.epsilon);
    for (int c = 0; c < n; ++c)
      st.memory[c] = st.memory[c] + eps * (in[c] - st.memory[c]);
    std::fill(st.accum.begin(), st.accum.end(), T(0));
    SpatialSmooth(st, st.memory);
    return true;
  }

  void CloseAgcLoop() {
    const T inv = T(1.0 / agc_[0].decimation);
    const std::vector<T>& m0 = agc_[0].memory;
    for (int c = 0; c < n_; ++c) {
      T und = (T(1) - m0[c]) * ohc_health_[c];
      T ng = ga_[c] * (und * und) + gb_[c] * und + gc_[c];
      dzb_[c] = (zr_[c] * und - zb_[c]) * inv;
      dg_[c] = (ng - g_[c]) * inv;
    }
  }

  Params p_;
  double fs_;
  int n_ = 0;
  std::vector<float> pole_freqs_;
  // CAR
  T vs_, voff_, ac_coeff_;
  std::vector<T> r1_, a0_, c0_, h_, g0_, ga_, gb_, gc_, zr_, ohc_health_;
  std::vector<T> z1_, z2_, za_, zb_, dzb_, zy_, g_, dg_, ac_, bm_, z1n_;
  // IHC
  double ihc_lpf_, out1_rate_, in1_rate_, out2_rate_, in2_rate_, output_gain_,
      rest_output_, rest_cap1_, rest_cap2_;
  std::vector<T> cap1_, cap2_, lpf1_, ihc_out_, vrecep_, nap_;
  // SYN
  double a1_, a2_, res_coeff_, syn_lpf_;
  double v_halfs_[kClasses], v_widths_[kClasses], agc_w_[kClasses];
  std::vector<T> n_fibers_, spont_p_, res_init_, spont_sub_, res_, slpf_;
  std::vector<T> syn_exp_;
  bool equal_widths_ = true;
  // AGC
  std::vector<AgcStage<T>> agc_;
  double detect_scale_ = 1;
  std::vector<T> smooth_tmp_;
};

}  // namespace kc

#endif  // KAIROS_KOXLEIAS_CARFAC_V3_H
