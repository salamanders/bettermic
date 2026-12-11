// Real-time 4-channel dual-webcam audio steering core (Pi 4B low-latency C++17).
//
// Architecture:
//   - Asymmetric WOLA STFT: 512-sample (16 ms) causal lookback, 64-sample (2 ms) hop,
//     128-sample (4 ms) synthesis taper -> 4.0 ms algorithmic delay with 62.5 Hz bins.
//   - Modes:
//       * srp       (default): 1000-4000 Hz Dual-Cam SRP-PHAT competitive angular gate.
//       * bloch:               Calibrated 125-8000 Hz Stokes/Bloch-Sphere GLRT + Adaptive SRP
//                              regime blend (solo clean passband + deep far null + per-bin
//                              multi-speaker overlap separation; requires --cal-file).
//       * bloch_sep:           Continuous 125-8000 Hz per-bin Stokes/Bloch-Sphere GLRT + SRP
//                              for maximum simultaneous cocktail-party separation (--cal-file).
//       * b2a:                 1000-4000 Hz room-normalized PHAT alignment mask.
//       * b6:                  1000-4000 Hz subband competitive angle-ratio mask.
//       * bypass:              Direct low-latency pass-through.
//   - Auto-detects paired ALSA capture & playback devices (--cam1/cam2/out auto).
//   - Optional SCHED_FIFO + CPU core pinning (--rt-core 3) and tight 2x64 ALSA periods.
//   - UDP live control on 127.0.0.1:5005 (DEG, MODE, FLOOR, CAL, STATUS).

#include <alsa/asoundlib.h>
#include <arpa/inet.h>
#include <linux/futex.h>
#include <netinet/in.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <complex>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kFs = 32000;
constexpr int kNfft = 512;       // 16 ms causal analysis lookback (62.5 Hz/bin)
constexpr int kHop = 64;         // 2 ms hop
constexpr int kSynLen = 128;     // 4 ms synthesis taper -> 4.0 ms algorithmic delay
constexpr int kBins = kNfft / 2 + 1;
constexpr int kSrpLo = 16;       // 1000 Hz (16 * 62.5 Hz)
constexpr int kSrpHi = 64;       // 4000 Hz (64 * 62.5 Hz) -> 49 bins
constexpr int kSrpBins = kSrpHi - kSrpLo + 1;
constexpr int kGridN = 33;       // -48..+48 deg in 3 deg steps
constexpr int kMaxCams = 8;
constexpr int kMaxMicsPerCam = 8;
constexpr uint32_t kBlochMagic = 0x424C4348u;
constexpr uint32_t kBlochVersion = 1u;
constexpr uint32_t kBlochVersionV2 = 2u;
constexpr int kBlochKm = 129;    // 0..8000 Hz at 62.5 Hz/bin
constexpr int kBlochGrid = 25;   // -45..+45 deg in 3.75 deg steps
constexpr int kBlochPairs = kBlochGrid * kBlochGrid;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kSoundSpeed = 343.0f;

std::atomic<bool> g_running{true};

void handle_signal(int) {
    g_running.store(false);
}

std::string to_lower_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim_copy(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

bool parse_float_token(const char* s, float& out) {
    if (!s || *s == '\0') return false;
    char* endp = nullptr;
    float v = std::strtof(s, &endp);
    if (endp == s || *endp != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

// ---------- Lightweight in-place radix-2 FFT (N = 512) ----------
class FastFFT512 {
public:
    FastFFT512() {
        for (int i = 0; i < kNfft; ++i) {
            int rev = 0;
            int x = i;
            for (int b = 0; b < 9; ++b) {
                rev = (rev << 1) | (x & 1);
                x >>= 1;
            }
            bitrev_[i] = rev;
        }
        for (int len = 2; len <= kNfft; len <<= 1) {
            int half = len >> 1;
            for (int j = 0; j < half; ++j) {
                float ang = -2.0f * kPi * static_cast<float>(j) / static_cast<float>(len);
                twiddle_fwd_[len / 2 + j] = {std::cos(ang), std::sin(ang)};
                twiddle_inv_[len / 2 + j] = {std::cos(ang), -std::sin(ang)};
            }
        }
    }

    void transform(std::array<std::complex<float>, kNfft>& a, bool inverse) const {
        for (int i = 0; i < kNfft; ++i) {
            int j = bitrev_[i];
            if (i < j) std::swap(a[i], a[j]);
        }
        const auto& tw = inverse ? twiddle_inv_ : twiddle_fwd_;
        for (int len = 2; len <= kNfft; len <<= 1) {
            int half = len >> 1;
            int tw_base = half;
            for (int i = 0; i < kNfft; i += len) {
                for (int j = 0; j < half; ++j) {
                    auto u = a[i + j];
                    auto v = a[i + j + half] * tw[tw_base + j];
                    a[i + j] = u + v;
                    a[i + j + half] = u - v;
                }
            }
        }
        if (inverse) {
            const float inv_n = 1.0f / static_cast<float>(kNfft);
            for (auto& c : a) c *= inv_n;
        }
    }

private:
    std::array<int, kNfft> bitrev_{};
    std::array<std::complex<float>, kNfft> twiddle_fwd_{};
    std::array<std::complex<float>, kNfft> twiddle_inv_{};
};

// ---------- Lock-free SPSC multi-channel hop ring (wait-free producer, futex-backed consumer wait) ----------
struct CamHop {
    int channels = 0;
    std::array<std::array<float, kHop>, kMaxMicsPerCam> ch{};
};

class HopRing {
public:
    explicit HopRing(size_t min_capacity = 8) {
        size_t cap = 2;
        while (cap < min_capacity) cap <<= 1;
        cap_ = cap;
        mask_ = cap - 1;
        buf_.resize(cap_);
    }

    // Producer-only (single capture thread): wait-free push; drops incoming hop if full.
    void push(const CamHop& h) {
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        const uint64_t hd = head_.load(std::memory_order_acquire);
        if (t - hd >= cap_) {
            slips_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        buf_[t & mask_] = h;
        const uint64_t next_t = t + 1;
        tail_.store(next_t, std::memory_order_release);
        wake_seq_.store(static_cast<uint32_t>(next_t), std::memory_order_release);
        // Pair with consumer_waiting_ store in pop_wait() to guarantee zero missed wakeups.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (consumer_waiting_.load(std::memory_order_relaxed) != 0) {
            static_assert(std::atomic<uint32_t>::is_always_lock_free,
                          "futex requires lock-free 32-bit atomic");
            static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t),
                          "futex requires 32-bit atomic storage");
            ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&wake_seq_),
                      FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
        }
    }

    // Consumer-only (DSP thread): wait-free non-blocking pop.
    bool try_pop(CamHop& out) {
        const uint64_t hd = head_.load(std::memory_order_relaxed);
        const uint64_t t = tail_.load(std::memory_order_acquire);
        if (t == hd) return false;
        out = buf_[hd & mask_];
        head_.store(hd + 1, std::memory_order_release);
        return true;
    }

    // Consumer-only (DSP thread): lock-free pop, parking via private futex only when empty.
    bool pop_wait(CamHop& out, int timeout_ms = 50) {
        if (try_pop(out)) return true;

        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(timeout_ms);
        while (g_running.load(std::memory_order_acquire)) {
            const uint32_t seq = wake_seq_.load(std::memory_order_acquire);
            consumer_waiting_.store(1, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_seq_cst);

            if (try_pop(out)) {
                consumer_waiting_.store(0, std::memory_order_relaxed);
                return true;
            }
            if (!g_running.load(std::memory_order_acquire)) {
                consumer_waiting_.store(0, std::memory_order_relaxed);
                return false;
            }

            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                consumer_waiting_.store(0, std::memory_order_relaxed);
                return false;
            }
            const auto rem_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
            timespec ts{};
            ts.tv_sec = static_cast<time_t>(rem_ns / 1000000000LL);
            ts.tv_nsec = static_cast<long>(rem_ns % 1000000000LL);

            ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&wake_seq_),
                      FUTEX_WAIT_PRIVATE, seq, &ts, nullptr, 0);
            consumer_waiting_.store(0, std::memory_order_relaxed);

            if (try_pop(out)) return true;
        }
        return false;
    }

    // Consumer-only (DSP thread): wait-free pop that trims backlog > 2 hops for async USB clock slip.
    bool pop_latest_synced(CamHop& out) {
        uint64_t hd = head_.load(std::memory_order_relaxed);
        const uint64_t t = tail_.load(std::memory_order_acquire);
        const uint64_t avail = t - hd;
        if (avail == 0) return false;
        if (avail > 2) {
            const uint64_t drop = avail - 2;
            hd += drop;
            slips_.fetch_add(drop, std::memory_order_relaxed);
        }
        out = buf_[hd & mask_];
        head_.store(hd + 1, std::memory_order_release);
        return true;
    }

    uint64_t slips() const { return slips_.load(std::memory_order_relaxed); }

private:
    size_t cap_ = 0;
    size_t mask_ = 0;
    std::vector<CamHop> buf_;

    alignas(64) std::atomic<uint64_t> head_{0};
    alignas(64) std::atomic<uint64_t> tail_{0};
    std::atomic<uint32_t> wake_seq_{0};
    std::atomic<uint32_t> consumer_waiting_{0};
    std::atomic<uint64_t> slips_{0};
};

// ---------- Lock-free shared steering parameters ----------
enum class SteerMode : int {
    kBypass = 0,
    kB2a = 1,
    kSrp = 2,
    kB6 = 3,
    kBloch = 4,
    kBlochSep = 5,
};

struct CamControl {
    std::atomic<float> deg{0.0f};
    std::atomic<bool> angle_active{true};
    std::atomic<int> channels{0};
    std::atomic<int> ch_l{0};
    std::atomic<int> ch_r{1};
    std::atomic<float> d_m{0.075f};
    std::atomic<float> offset_s{0.0f};
    std::atomic<float> r_inv_gain{1.0f};
    std::atomic<float> srp_ref{0.35f};
    std::atomic<float> level_trim{1.0f};
    std::atomic<uint64_t> xruns{0};
    bool cal_overridden = false;
};

struct ControlState {
    ControlState() {
        // Backward-compatible C925e calibration defaults for slots 0 & 1; neutral for slots 2..7
        cam[0].d_m.store(0.0846f);
        cam[0].offset_s.store(-5.3e-6f);
        cam[0].r_inv_gain.store(1.718f);  // 1 / 10^(-4.70/20)
        cam[0].srp_ref.store(0.270f);

        cam[1].d_m.store(0.0703f);
        cam[1].offset_s.store(8.6e-6f);
        cam[1].r_inv_gain.store(1.302f);  // 1 / 10^(-2.29/20)
        cam[1].srp_ref.store(0.451f);
    }

    std::array<CamControl, kMaxCams> cam{};
    std::atomic<int> num_cams{0};
    std::atomic<int> primary_cam{-1};      // -1 = auto, 0..N-1 = explicit 0-based index
    std::atomic<int> active_primary{0};
    std::atomic<float> ild_weight{0.0f};
    std::atomic<int> mode{static_cast<int>(SteerMode::kSrp)};
    std::atomic<float> floor_gain{0.04f};
    std::atomic<bool> floor_overridden{false};
    std::atomic<uint32_t> cal_version{1};

    // Telemetry updated by DSP thread
    std::atomic<float> last_mask{1.0f};
    std::atomic<float> last_rms_dbfs{-90.0f};
    std::atomic<float> last_hop_us{0.0f};
    std::atomic<uint64_t> hops_processed{0};
    std::atomic<uint64_t> xruns_out{0};
};

// ---------- Calibrated Stokes/Bloch-Sphere GLRT Tables (v1 dual-cam or v2 N-cam) ----------
struct BlochCamCal {
    bool valid = false;
    float weight = 1.0f;
    float fast_blend = 0.0f;
    float alpha_fast = 0.24f;
    float alpha_slow = 0.10f;
    float slope = 0.0f;
    float off = 0.0f;
    float ref = 0.35f;
    std::array<float, kBins> g_inv{};
    std::array<float, kBlochGrid> g_u{};
    std::array<std::array<std::array<float, 3>, kBlochGrid>, kBlochKm> W_kgc{};
    std::array<std::array<float, kBlochGrid>, kBlochKm> c_kg{};
    std::array<std::array<float, kBlochPairs>, kBlochKm> D_kgg{};
};

struct BlochCalData {
    bool valid = false;
    uint32_t version = 0;
    float st_a = 1.0f, st_b = 0.0f;
    std::vector<BlochCamCal> cams;
};

bool load_bloch_cal_file(const std::string& path, BlochCalData& out, ControlState& ctrl) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::cerr << "[CAL] Failed to open calibration file: " << path << "\n";
        return false;
    }
    uint32_t hdr[4] = {0, 0, 0, 0};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || hdr[0] != kBlochMagic ||
        (hdr[1] != kBlochVersion && hdr[1] != kBlochVersionV2) ||
        hdr[2] != static_cast<uint32_t>(kBlochKm) ||
        hdr[3] != static_cast<uint32_t>(kBlochGrid)) {
        std::cerr << "[CAL] Invalid header in calibration file: " << path << "\n";
        return false;
    }

    auto read_floats = [&](float* dst, size_t count) -> bool {
        ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count * sizeof(float)));
        if (!ifs) return false;
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(dst[i])) return false;
        }
        return true;
    };

    out.cams.clear();
    out.valid = false;
    out.version = hdr[1];

    if (hdr[1] == kBlochVersion) {
        float sc[8] = {};
        if (!read_floats(sc, 8)) {
            std::cerr << "[CAL] Truncated scalar header in: " << path << "\n";
            return false;
        }
        out.cams.resize(2);
        auto& c0 = out.cams[0];
        auto& c1 = out.cams[1];
        c0.slope = sc[0];
        c0.off = sc[1];
        c0.ref = std::max(0.15f, sc[2]);
        c0.weight = 0.35f;
        c0.fast_blend = 0.0f;
        c0.alpha_fast = 0.04f;
        c0.alpha_slow = 0.04f;

        c1.slope = sc[3];
        c1.off = sc[4];
        c1.ref = std::max(0.15f, sc[5]);
        c1.weight = 1.0f;
        c1.fast_blend = 0.45f;
        c1.alpha_fast = 0.24f;
        c1.alpha_slow = 0.10f;

        out.st_a = sc[6];
        out.st_b = sc[7];

        if (!read_floats(c0.g_inv.data(), kBins) ||
            !read_floats(c1.g_inv.data(), kBins) ||
            !read_floats(c0.g_u.data(), kBlochGrid) ||
            !read_floats(c1.g_u.data(), kBlochGrid) ||
            !read_floats(&c0.W_kgc[0][0][0], kBlochKm * kBlochGrid * 3) ||
            !read_floats(&c0.c_kg[0][0], kBlochKm * kBlochGrid) ||
            !read_floats(&c0.D_kgg[0][0], kBlochKm * kBlochPairs) ||
            !read_floats(&c1.W_kgc[0][0][0], kBlochKm * kBlochGrid * 3) ||
            !read_floats(&c1.c_kg[0][0], kBlochKm * kBlochGrid) ||
            !read_floats(&c1.D_kgg[0][0], kBlochKm * kBlochPairs)) {
            std::cerr << "[CAL] Truncated or non-finite table data in: " << path << "\n";
            return false;
        }

        for (int k = 0; k < kBlochKm; ++k) {
            for (int p = 0; p < kBlochPairs; ++p) {
                if (c0.D_kgg[k][p] <= 0.0f || c1.D_kgg[k][p] <= 0.0f) {
                    std::cerr << "[CAL] Non-positive Fisher distance in: " << path << "\n";
                    return false;
                }
            }
        }
        c0.valid = true;
        c1.valid = true;
        out.valid = true;
    } else {
        uint32_t num_cams = 0;
        ifs.read(reinterpret_cast<char*>(&num_cams), sizeof(num_cams));
        if (!ifs || num_cams < 1 || num_cams > static_cast<uint32_t>(kMaxCams)) {
            std::cerr << "[CAL] Invalid num_cams=" << num_cams << " in v2 cal file: " << path << "\n";
            return false;
        }
        out.cams.resize(num_cams);
        bool any_valid = false;
        for (uint32_t ci = 0; ci < num_cams; ++ci) {
            uint32_t flags = 0;
            ifs.read(reinterpret_cast<char*>(&flags), sizeof(flags));
            if (!ifs) {
                std::cerr << "[CAL] Truncated v2 camera header in: " << path << "\n";
                return false;
            }
            float meta[7] = {};
            if (!read_floats(meta, 7)) {
                std::cerr << "[CAL] Non-finite v2 camera metadata in: " << path << "\n";
                return false;
            }
            auto& cc = out.cams[ci];
            cc.weight = meta[0];
            cc.fast_blend = std::clamp(meta[1], 0.0f, 1.0f);
            cc.alpha_fast = std::clamp(meta[2], 0.005f, 1.0f);
            cc.alpha_slow = std::clamp(meta[3], 0.005f, 1.0f);
            cc.slope = meta[4];
            cc.off = meta[5];
            cc.ref = std::max(0.15f, meta[6]);

            if ((flags & 1u) != 0u) {
                if (!read_floats(cc.g_inv.data(), kBins) ||
                    !read_floats(cc.g_u.data(), kBlochGrid) ||
                    !read_floats(&cc.W_kgc[0][0][0], kBlochKm * kBlochGrid * 3) ||
                    !read_floats(&cc.c_kg[0][0], kBlochKm * kBlochGrid) ||
                    !read_floats(&cc.D_kgg[0][0], kBlochKm * kBlochPairs)) {
                    std::cerr << "[CAL] Truncated or non-finite v2 table data in: " << path << "\n";
                    return false;
                }
                for (int k = 0; k < kBlochKm; ++k) {
                    for (int p = 0; p < kBlochPairs; ++p) {
                        if (cc.D_kgg[k][p] <= 0.0f) {
                            std::cerr << "[CAL] Non-positive Fisher distance in: " << path << "\n";
                            return false;
                        }
                    }
                }
                cc.valid = true;
                any_valid = true;
            }
        }
        if (!any_valid) {
            std::cerr << "[CAL] v2 calibration file has no valid stereo camera tables: " << path << "\n";
            return false;
        }
        out.valid = true;
    }

    for (size_t ci = 0; ci < out.cams.size() && ci < static_cast<size_t>(kMaxCams); ++ci) {
        if (!out.cams[ci].valid) continue;
        ctrl.cam[ci].d_m.store(out.cams[ci].slope * kSoundSpeed);
        ctrl.cam[ci].offset_s.store(out.cams[ci].off);
        ctrl.cam[ci].srp_ref.store(out.cams[ci].ref);
        ctrl.cam[ci].cal_overridden = true;
    }
    ctrl.cal_version.fetch_add(1);
    return true;
}

// ---------- Optional Real-Time Thread Pinning ----------
void try_enable_realtime(int core_id) {
    if (core_id >= 0) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(core_id, &cpuset);
        if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset) == 0) {
            std::cerr << "[RT] Pinned DSP thread to CPU core " << core_id << "\n";
        }
    }
    sched_param sp{};
    sp.sched_priority = 80;
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) == 0) {
        mlockall(MCL_CURRENT | MCL_FUTURE);
        std::cerr << "[RT] Enabled SCHED_FIFO priority 80 + mlockall\n";
    } else {
        std::cerr << "[RT] Running normal priority (run with sudo or rtprio limits for SCHED_FIFO)\n";
    }
}

// ---------- ALSA helpers ----------
int probe_alsa_hw_channels(const std::string& dev) {
    std::string hw_dev = dev;
    if (hw_dev.rfind("plughw:", 0) == 0) {
        hw_dev = "hw:" + hw_dev.substr(7);
    }
    snd_pcm_t* pcm = nullptr;
    if (snd_pcm_open(&pcm, hw_dev.c_str(), SND_PCM_STREAM_CAPTURE, 0) < 0 || !pcm) {
        return 2;
    }
    snd_pcm_hw_params_t* hw = nullptr;
    snd_pcm_hw_params_alloca(&hw);
    snd_pcm_hw_params_any(pcm, hw);
    unsigned int ch_min = 0, ch_max = 0;
    int ch_out = 2;
    if (snd_pcm_hw_params_get_channels_min(hw, &ch_min) == 0 &&
        snd_pcm_hw_params_get_channels_max(hw, &ch_max) == 0 &&
        ch_max > 0) {
        ch_out = (ch_max > 32) ? 2 : static_cast<int>(std::clamp(ch_max, 1u, static_cast<unsigned int>(kMaxMicsPerCam)));
    }
    snd_pcm_close(pcm);
    return ch_out;
}

snd_pcm_t* open_alsa_pcm(const std::string& dev, snd_pcm_stream_t stream,
                         unsigned int channels, unsigned int period_frames,
                         unsigned int periods, unsigned int* out_rate = nullptr,
                         unsigned int* out_channels = nullptr, bool quiet = false) {
    snd_pcm_t* pcm = nullptr;
    int err = snd_pcm_open(&pcm, dev.c_str(), stream, 0);
    if (err < 0) {
        if (!quiet) {
            std::cerr << "ALSA open failed for " << dev << ": " << snd_strerror(err) << "\n";
        }
        return nullptr;
    }

    snd_pcm_hw_params_t* hw = nullptr;
    snd_pcm_hw_params_alloca(&hw);
    snd_pcm_hw_params_any(pcm, hw);
    snd_pcm_hw_params_set_access(pcm, hw, SND_PCM_ACCESS_RW_INTERLEAVED);
    if (snd_pcm_hw_params_set_format(pcm, hw, SND_PCM_FORMAT_S16_LE) < 0) {
        if (!quiet) std::cerr << "ALSA S16_LE unsupported on " << dev << "\n";
        snd_pcm_close(pcm);
        return nullptr;
    }
    unsigned int ch = channels;
    if (stream == SND_PCM_STREAM_PLAYBACK) {
        snd_pcm_hw_params_set_channels_near(pcm, hw, &ch);
    } else if (snd_pcm_hw_params_set_channels(pcm, hw, ch) < 0) {
        if (!quiet) std::cerr << "ALSA channels=" << ch << " unsupported on " << dev << "\n";
        snd_pcm_close(pcm);
        return nullptr;
    }

    unsigned int rate = kFs;
    snd_pcm_hw_params_set_rate_near(pcm, hw, &rate, nullptr);
    snd_pcm_uframes_t period = period_frames;
    snd_pcm_hw_params_set_period_size_near(pcm, hw, &period, nullptr);
    snd_pcm_uframes_t buffer = period * periods;
    snd_pcm_hw_params_set_buffer_size_near(pcm, hw, &buffer);

    err = snd_pcm_hw_params(pcm, hw);
    if (err < 0) {
        if (!quiet) {
            std::cerr << "ALSA hw_params failed for " << dev << ": " << snd_strerror(err) << "\n";
        }
        snd_pcm_close(pcm);
        return nullptr;
    }

    snd_pcm_hw_params_get_rate(hw, &rate, nullptr);
    snd_pcm_hw_params_get_channels(hw, &ch);
    if (out_rate) *out_rate = rate;
    if (out_channels) *out_channels = ch;

    snd_pcm_prepare(pcm);
    std::cerr << "[ALSA] Opened " << dev
              << (stream == SND_PCM_STREAM_CAPTURE ? " (capture)" : " (playback)")
              << " ch=" << ch << " rate=" << rate << " period=" << period << " buffer=" << buffer << "\n";
    return pcm;
}

void capture_thread_fn(int cam_idx, const std::string& dev, unsigned int periods,
                       HopRing& ring, ControlState& ctrl) {
    const int hw_ch = probe_alsa_hw_channels(dev);
    unsigned int actual_rate = 0;
    unsigned int actual_ch = static_cast<unsigned int>(hw_ch);

    snd_pcm_t* pcm = open_alsa_pcm(dev, SND_PCM_STREAM_CAPTURE,
                                   static_cast<unsigned int>(hw_ch), kHop, periods,
                                   &actual_rate, &actual_ch, true);
    if (dev.rfind("hw:", 0) == 0 && (!pcm || actual_rate != static_cast<unsigned int>(kFs))) {
        if (pcm) {
            snd_pcm_close(pcm);
            pcm = nullptr;
        }
        std::string plug_dev = "plug" + dev;
        pcm = open_alsa_pcm(plug_dev, SND_PCM_STREAM_CAPTURE,
                            static_cast<unsigned int>(hw_ch), kHop, periods,
                            &actual_rate, &actual_ch, false);
        if (pcm) {
            std::cerr << "[ALSA] cam" << (cam_idx + 1) << " using " << plug_dev
                      << " locked to ch=" << actual_ch << " at " << actual_rate << " Hz\n";
        }
    } else if (!pcm) {
        // Retry once non-quietly for clear error log
        pcm = open_alsa_pcm(dev, SND_PCM_STREAM_CAPTURE,
                            static_cast<unsigned int>(hw_ch), kHop, periods,
                            &actual_rate, &actual_ch, false);
    }

    if (!pcm) {
        if (cam_idx == 0) {
            g_running.store(false);
        } else {
            std::cerr << "[ALSA] cam" << (cam_idx + 1) << " disabled (open failed)\n";
        }
        return;
    }

    const int nch = std::clamp(static_cast<int>(actual_ch), 1, kMaxMicsPerCam);
    ctrl.cam[cam_idx].channels.store(nch);

    std::vector<int16_t> raw(static_cast<size_t>(kHop) * static_cast<size_t>(nch), 0);
    CamHop hop{};
    hop.channels = nch;
    constexpr float kScale = 1.0f / 32768.0f;

    while (g_running.load()) {
        snd_pcm_sframes_t got = snd_pcm_readi(pcm, raw.data(), kHop);
        if (got == -EPIPE) {
            ctrl.cam[cam_idx].xruns.fetch_add(1);
            snd_pcm_prepare(pcm);
            continue;
        } else if (got < 0) {
            got = snd_pcm_recover(pcm, static_cast<int>(got), 1);
            if (got < 0) break;
            continue;
        }
        if (got == kHop) {
            for (int i = 0; i < kHop; ++i) {
                for (int c = 0; c < nch; ++c) {
                    hop.ch[c][i] = static_cast<float>(raw[static_cast<size_t>(i) * nch + c]) * kScale;
                }
            }
            ring.push(hop);
        }
    }
    snd_pcm_close(pcm);
}

// ---------- WAV I/O for offline testing & recording ----------
class WavWriterMono {
public:
    bool open(const std::string& path, uint32_t fs) {
        f_.open(path, std::ios::binary);
        if (!f_) return false;
        fs_ = fs;
        data_bytes_ = 0;
        write_header();
        return true;
    }

    void write_hop(const float* samples, size_t n) {
        if (!f_) return;
        std::array<int16_t, kHop> pcm{};
        for (size_t i = 0; i < n; ++i) {
            float v = std::clamp(samples[i], -0.999f, 0.999f);
            pcm[i] = static_cast<int16_t>(std::lrint(v * 32767.0f));
        }
        f_.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(n * sizeof(int16_t)));
        data_bytes_ += static_cast<uint32_t>(n * sizeof(int16_t));
    }

    void close() {
        if (!f_) return;
        f_.seekp(0);
        write_header();
        f_.close();
    }

    ~WavWriterMono() { close(); }

private:
    void write_header() {
        uint16_t audio_fmt = 1;
        uint16_t num_ch = 1;
        uint16_t bits = 16;
        uint32_t byte_rate = fs_ * num_ch * (bits / 8);
        uint16_t block_align = num_ch * (bits / 8);
        uint32_t riff_size = 36 + data_bytes_;

        f_.write("RIFF", 4);
        f_.write(reinterpret_cast<const char*>(&riff_size), 4);
        f_.write("WAVEfmt ", 8);
        uint32_t fmt_size = 16;
        f_.write(reinterpret_cast<const char*>(&fmt_size), 4);
        f_.write(reinterpret_cast<const char*>(&audio_fmt), 2);
        f_.write(reinterpret_cast<const char*>(&num_ch), 2);
        f_.write(reinterpret_cast<const char*>(&fs_), 4);
        f_.write(reinterpret_cast<const char*>(&byte_rate), 4);
        f_.write(reinterpret_cast<const char*>(&block_align), 2);
        f_.write(reinterpret_cast<const char*>(&bits), 2);
        f_.write("data", 4);
        f_.write(reinterpret_cast<const char*>(&data_bytes_), 4);
    }

    std::ofstream f_;
    uint32_t fs_ = kFs;
    uint32_t data_bytes_ = 0;
};

bool read_wav_multich(const std::string& path, std::vector<CamHop>& hops, int& out_channels) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    char hdr[12];
    ifs.read(hdr, 12);
    if (!ifs || std::memcmp(hdr, "RIFF", 4) != 0 || std::memcmp(hdr + 8, "WAVE", 4) != 0) return false;

    uint16_t audio_fmt = 0;
    uint16_t channels = 0;
    uint32_t wav_fs = 0;
    uint16_t bits = 0;
    uint32_t data_size = 0;
    while (ifs) {
        char cid[4];
        uint32_t csz = 0;
        ifs.read(cid, 4);
        ifs.read(reinterpret_cast<char*>(&csz), 4);
        if (!ifs) break;
        if (std::memcmp(cid, "fmt ", 4) == 0 && csz >= 16) {
            uint32_t byte_rate = 0;
            uint16_t block_align = 0;
            ifs.read(reinterpret_cast<char*>(&audio_fmt), 2);
            ifs.read(reinterpret_cast<char*>(&channels), 2);
            ifs.read(reinterpret_cast<char*>(&wav_fs), 4);
            ifs.read(reinterpret_cast<char*>(&byte_rate), 4);
            ifs.read(reinterpret_cast<char*>(&block_align), 2);
            ifs.read(reinterpret_cast<char*>(&bits), 2);
            uint32_t rem = (csz > 16) ? (csz - 16) : 0;
            if (csz & 1u) rem += 1;
            if (rem > 0) ifs.seekg(static_cast<std::streamoff>(rem), std::ios::cur);
        } else if (std::memcmp(cid, "data", 4) == 0) {
            data_size = csz;
            break;
        } else {
            uint32_t skip = csz + (csz & 1u);
            ifs.seekg(static_cast<std::streamoff>(skip), std::ios::cur);
        }
    }

    if (channels < 1 || channels > kMaxMicsPerCam || wav_fs == 0 || data_size == 0 || bits != 16) {
        return false;
    }
    if (audio_fmt != 1 && audio_fmt != 0xFFFEu) {
        return false;
    }

    size_t frame_bytes = static_cast<size_t>(channels) * 2;
    size_t n_frames = data_size / frame_bytes;
    if (n_frames < static_cast<size_t>(kHop)) return false;

    std::vector<int16_t> raw(n_frames * channels);
    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(n_frames * frame_bytes));
    size_t bytes_got = static_cast<size_t>(ifs.gcount());
    n_frames = std::min(n_frames, bytes_got / frame_bytes);

    constexpr float kScale = 1.0f / 32768.0f;
    out_channels = static_cast<int>(channels);

    if (wav_fs == static_cast<uint32_t>(kFs)) {
        size_t n_hops = n_frames / kHop;
        hops.assign(n_hops, CamHop{});
        for (size_t h = 0; h < n_hops; ++h) {
            hops[h].channels = out_channels;
            for (int i = 0; i < kHop; ++i) {
                size_t base = (h * kHop + static_cast<size_t>(i)) * channels;
                for (int c = 0; c < out_channels; ++c) {
                    hops[h].ch[c][i] = static_cast<float>(raw[base + static_cast<size_t>(c)]) * kScale;
                }
            }
        }
        return true;
    }

    // Linearly resample heterogenous sample rates (e.g. 16 / 44.1 / 48 kHz) to 32 kHz
    double step = static_cast<double>(wav_fs) / static_cast<double>(kFs);
    size_t out_frames = static_cast<size_t>(std::llround(static_cast<double>(n_frames) / step));
    size_t n_hops = out_frames / kHop;
    hops.assign(n_hops, CamHop{});
    for (size_t h = 0; h < n_hops; ++h) {
        hops[h].channels = out_channels;
        for (int i = 0; i < kHop; ++i) {
            double src = static_cast<double>(h * kHop + static_cast<size_t>(i)) * step;
            size_t idx0 = static_cast<size_t>(src);
            if (idx0 >= n_frames) idx0 = n_frames - 1;
            size_t idx1 = std::min(idx0 + 1, n_frames - 1);
            float frac = static_cast<float>(src - static_cast<double>(idx0));
            for (int c = 0; c < out_channels; ++c) {
                float s0 = static_cast<float>(raw[idx0 * channels + static_cast<size_t>(c)]) * kScale;
                float s1 = static_cast<float>(raw[idx1 * channels + static_cast<size_t>(c)]) * kScale;
                hops[h].ch[c][i] = s0 + (s1 - s0) * frac;
            }
        }
    }
    std::cerr << "[WAV] Resampled " << path << " " << wav_fs << " -> " << kFs
              << " Hz (" << out_channels << " ch)\n";
    return true;
}

// ---------- UDP control server ----------
bool parse_angle_token(const std::string& tok, float& out_deg, bool& out_active) {
    std::string low = to_lower_copy(tok);
    if (low == "off" || low == "nan" || low == "none" || low == "-") {
        out_deg = 0.0f;
        out_active = false;
        return true;
    }
    float d = 0.0f;
    if (!parse_float_token(tok.c_str(), d)) return false;
    out_deg = std::clamp(d, -90.0f, 90.0f);
    out_active = true;
    return true;
}

void udp_control_thread_fn(int port, ControlState& ctrl) {
    int sock = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0) {
        std::cerr << "[UDP] Failed to create socket\n";
        return;
    }
    int opt = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    timeval tv{0, 100000};
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::cerr << "[UDP] Bind failed on port " << port << "\n";
        ::close(sock);
        return;
    }
    std::cerr << "[UDP] Listening on 127.0.0.1:" << port
              << " (DEG <d1|off> [d2 ... dN], PRIMARY <1..N|auto>, MODE <...>, FLOOR <f>, CAL ..., CALCAM ..., STATUS)\n";

    char buf[512];
    while (g_running.load()) {
        sockaddr_in peer{};
        socklen_t peer_len = sizeof(peer);
        ssize_t n = ::recvfrom(sock, buf, sizeof(buf) - 1, 0,
                               reinterpret_cast<sockaddr*>(&peer), &peer_len);
        if (n <= 0) continue;
        buf[n] = '\0';

        std::istringstream iss(buf);
        std::string cmd;
        iss >> cmd;
        std::string reply = "OK\n";

        if (cmd == "DEG") {
            std::vector<std::string> toks;
            std::string tok;
            while (iss >> tok) toks.push_back(tok);
            if (toks.empty()) {
                reply = "ERR usage: DEG <deg1|off> [deg2 ... degN]\n";
            } else if (toks.size() == 1) {
                float d = 0.0f;
                bool act = true;
                if (parse_angle_token(toks[0], d, act)) {
                    for (int c = 0; c < kMaxCams; ++c) {
                        ctrl.cam[c].deg.store(d);
                        ctrl.cam[c].angle_active.store(act);
                    }
                    reply = "OK DEG " + (act ? std::to_string(d) : std::string("off")) + "\n";
                } else {
                    reply = "ERR invalid angle\n";
                }
            } else {
                std::ostringstream ok_s;
                ok_s << "OK DEG";
                bool err = false;
                for (size_t c = 0; c < toks.size() && c < static_cast<size_t>(kMaxCams); ++c) {
                    float d = 0.0f;
                    bool act = true;
                    if (!parse_angle_token(toks[c], d, act)) {
                        err = true;
                        break;
                    }
                    ctrl.cam[c].deg.store(d);
                    ctrl.cam[c].angle_active.store(act);
                    ok_s << " " << (act ? std::to_string(d) : std::string("off"));
                }
                reply = err ? "ERR invalid angle in list\n" : (ok_s.str() + "\n");
            }
        } else if (cmd == "PRIMARY") {
            std::string p;
            iss >> p;
            std::string low = to_lower_copy(p);
            if (low == "auto") {
                ctrl.primary_cam.store(-1);
                reply = "OK PRIMARY auto\n";
            } else {
                char* endp = nullptr;
                long idx = std::strtol(p.c_str(), &endp, 10);
                int nc = std::max(1, ctrl.num_cams.load());
                if (endp != p.c_str() && *endp == '\0' && idx >= 1 && idx <= nc) {
                    ctrl.primary_cam.store(static_cast<int>(idx - 1));
                    reply = "OK PRIMARY " + std::to_string(idx) + "\n";
                } else {
                    reply = "ERR usage: PRIMARY <1..N|auto>\n";
                }
            }
        } else if (cmd == "MODE") {
            std::string m;
            iss >> m;
            if (m == "bypass") ctrl.mode.store(static_cast<int>(SteerMode::kBypass));
            else if (m == "b2a") ctrl.mode.store(static_cast<int>(SteerMode::kB2a));
            else if (m == "srp") ctrl.mode.store(static_cast<int>(SteerMode::kSrp));
            else if (m == "b6") ctrl.mode.store(static_cast<int>(SteerMode::kB6));
            else if (m == "bloch") ctrl.mode.store(static_cast<int>(SteerMode::kBloch));
            else if (m == "bloch_sep") ctrl.mode.store(static_cast<int>(SteerMode::kBlochSep));
            else reply = "ERR modes: bypass | b2a | srp | b6 | bloch | bloch_sep\n";
        } else if (cmd == "FLOOR") {
            float fl = 0.04f;
            if (iss >> fl) {
                ctrl.floor_gain.store(std::clamp(fl, 0.01f, 0.9f));
                ctrl.floor_overridden.store(true);
            }
        } else if (cmd == "CAL") {
            float g1_db = 0.0f, g2_db = 0.0f, o1_us = 0.0f, o2_us = 0.0f;
            if (iss >> g1_db >> g2_db >> o1_us >> o2_us) {
                ctrl.cam[0].r_inv_gain.store(std::pow(10.0f, -g1_db / 20.0f));
                ctrl.cam[1].r_inv_gain.store(std::pow(10.0f, -g2_db / 20.0f));
                ctrl.cam[0].offset_s.store(o1_us * 1e-6f);
                ctrl.cam[1].offset_s.store(o2_us * 1e-6f);
                ctrl.cam[0].cal_overridden = true;
                ctrl.cam[1].cal_overridden = true;
                ctrl.cal_version.fetch_add(1);
            } else {
                reply = "ERR usage: CAL <fr_over_fl_1_db> <fr_over_fl_2_db> <o1_us> <o2_us>\n";
            }
        } else if (cmd == "CALCAM") {
            int idx_1b = 0;
            float g_db = 0.0f, o_us = 0.0f;
            if ((iss >> idx_1b >> g_db >> o_us) && idx_1b >= 1 && idx_1b <= kMaxCams) {
                size_t ci = static_cast<size_t>(idx_1b - 1);
                ctrl.cam[ci].r_inv_gain.store(std::pow(10.0f, -g_db / 20.0f));
                ctrl.cam[ci].offset_s.store(o_us * 1e-6f);
                float d_m = 0.0f, srp_ref = 0.0f, trim_db = 0.0f;
                if (iss >> d_m) ctrl.cam[ci].d_m.store(std::max(0.005f, d_m));
                if (iss >> srp_ref) ctrl.cam[ci].srp_ref.store(std::max(0.10f, srp_ref));
                if (iss >> trim_db) ctrl.cam[ci].level_trim.store(std::pow(10.0f, trim_db / 20.0f));
                ctrl.cam[ci].cal_overridden = true;
                ctrl.cal_version.fetch_add(1);
            } else {
                reply = "ERR usage: CALCAM <1..N> <g_db> <o_us> [d_m] [srp_ref] [trim_db]\n";
            }
        } else if (cmd == "STATUS") {
            int nc = std::clamp(ctrl.num_cams.load(), 1, kMaxCams);
            std::ostringstream oss;
            oss << "cams=" << nc
                << " primary=" << (ctrl.active_primary.load() + 1)
                << " deg1=" << (ctrl.cam[0].angle_active.load() ? std::to_string(ctrl.cam[0].deg.load()) : "off")
                << " deg2=" << (ctrl.cam[1].angle_active.load() ? std::to_string(ctrl.cam[1].deg.load()) : "off")
                << " degs=";
            for (int c = 0; c < nc; ++c) {
                if (c > 0) oss << ",";
                oss << (ctrl.cam[c].angle_active.load() ? std::to_string(ctrl.cam[c].deg.load()) : "off");
            }
            oss << " ch=";
            for (int c = 0; c < nc; ++c) {
                if (c > 0) oss << ",";
                oss << ctrl.cam[c].channels.load();
            }
            oss << " mode=" << ctrl.mode.load()
                << " mask=" << ctrl.last_mask.load()
                << " rms_dbfs=" << ctrl.last_rms_dbfs.load()
                << " hop_us=" << ctrl.last_hop_us.load()
                << " hops=" << ctrl.hops_processed.load()
                << " xruns=";
            for (int c = 0; c < nc; ++c) {
                oss << ctrl.cam[c].xruns.load() << "/";
            }
            oss << ctrl.xruns_out.load() << "\n";
            reply = oss.str();
        } else {
            reply = "ERR unknown command\n";
        }

        ::sendto(sock, reply.data(), reply.size(), 0,
                 reinterpret_cast<sockaddr*>(&peer), peer_len);
    }
    ::close(sock);
}

// ---------- Real-time Asymmetric WOLA Steering Engine (512-pt lookback, 64-pt hop, 4 ms delay) ----------
class SteerEngine {
public:
    SteerEngine() {
        // Exact-COLA asymmetric analysis/synthesis windows:
        // Analysis looks back 512 samples (16 ms); synthesis uses only the final 128 samples (4 ms).
        constexpr int kHist = kNfft - kSynLen;  // 384
        std::array<float, kSynLen> hann_syn{};
        for (int n = 0; n < kSynLen; ++n) {
            hann_syn[n] = 0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(n) / static_cast<float>(kSynLen)));
        }
        for (int n = 0; n < 448; ++n) {
            win_a_[n] = 0.5f * (1.0f - std::cos(kPi * static_cast<float>(n) / 448.0f));
        }
        for (int n = 0; n < 64; ++n) {
            win_a_[448 + n] = 0.5f * (1.0f + std::cos(kPi * static_cast<float>(n) / 64.0f));
        }
        for (float& v : win_a_) v = std::max(v, 1e-4f);

        win_s_.fill(0.0f);
        for (int n = 0; n < kSynLen; ++n) {
            win_s_[kHist + n] = hann_syn[n] / win_a_[kHist + n];
        }
        // Normalize exact COLA over the 64-sample overlap
        for (int i = 0; i < kHop; ++i) {
            float s = win_a_[kHist + i] * win_s_[kHist + i] +
                      win_a_[kHist + kHop + i] * win_s_[kHist + kHop + i];
            win_s_[kHist + i] /= s;
            win_s_[kHist + kHop + i] /= s;
        }
        for (int k = 0; k < kBins; ++k) {
            freqs_[k] = static_cast<float>(k) * (static_cast<float>(kFs) / static_cast<float>(kNfft));
        }
        for (int g = 0; g < kGridN; ++g) {
            grid_deg_[g] = -48.0f + 3.0f * static_cast<float>(g);
        }
    }

    void set_bloch_cal(const BlochCalData* cal) {
        cal_ = cal;
    }

    void rebuild_grid_if_needed(const ControlState& ctrl) {
        uint32_t ver = ctrl.cal_version.load();
        if (ver == built_cal_ver_) return;
        built_cal_ver_ = ver;
        constexpr float kInvGrid = 1.0f / static_cast<float>(kGridN);
        for (int c = 0; c < kMaxCams; ++c) {
            const float d_c = ctrl.cam[c].d_m.load();
            const float o_c = ctrl.cam[c].offset_s.load();
            for (int g = 0; g < kGridN; ++g) {
                float s = std::sin(grid_deg_[g] * kPi / 180.0f);
                float t_c = (d_c / kSoundSpeed) * s + o_c;
                for (int b = 0; b < kSrpBins; ++b) {
                    float f = freqs_[kSrpLo + b];
                    float p = -2.0f * kPi * f * t_c;
                    cams_[c].grid_e[g][b] = {std::cos(p), std::sin(p)};
                }
            }
            for (int b = 0; b < kSrpBins; ++b) {
                std::complex<float> sum{0.0f, 0.0f};
                for (int g = 0; g < kGridN; ++g) {
                    sum += cams_[c].grid_e[g][b];
                }
                cams_[c].grid_u_d[b] = std::conj(sum * kInvGrid);
            }
        }
    }

    void process_hop(const CamHop* hops, const bool* has_cam, int num_cams,
                     ControlState& ctrl, std::array<float, kHop>& out_hop) {
        auto t0 = std::chrono::steady_clock::now();
        rebuild_grid_if_needed(ctrl);

        const int nc = std::clamp(num_cams, 1, kMaxCams);
        bool active[kMaxCams]{};
        bool directional[kMaxCams]{};
        int active_idxs[kMaxCams]{};
        int dir_idxs[kMaxCams]{};
        int num_active = 0;
        int num_dir = 0;

        for (int c = 0; c < nc; ++c) {
            if (has_cam[c] && hops[c].channels >= 1) {
                active[c] = true;
                active_idxs[num_active++] = c;
                if (hops[c].channels >= 2 && ctrl.cam[c].angle_active.load()) {
                    directional[c] = true;
                    dir_idxs[num_dir++] = c;
                }
            }
        }

        if (num_active == 0) {
            out_hop.fill(0.0f);
            update_telemetry(out_hop, 0.0f, t0, ctrl);
            return;
        }

        // Select primary output camera (preserve cam2 default when 2 stereo cams are present)
        int req_prim = ctrl.primary_cam.load();
        int prim = -1;
        if (req_prim >= 0 && req_prim < nc && active[req_prim]) {
            prim = req_prim;
        } else if (nc == 2 && active[1] && hops[1].channels >= 2) {
            prim = 1;
        } else if (num_dir > 0) {
            prim = (directional[1]) ? 1 : dir_idxs[0];
        } else {
            for (int i = 0; i < num_active; ++i) {
                int c = active_idxs[i];
                if (hops[c].channels >= 2) {
                    prim = c;
                    break;
                }
            }
            if (prim < 0) prim = active_idxs[0];
        }
        ctrl.active_primary.store(prim);

        if (cur_prim_ >= 0 && cur_prim_ != prim && active[cur_prim_]) {
            xfade_from_prim_ = cur_prim_;
            xfade_rem_ = 8;
        }
        cur_prim_ = prim;

        // Shift buffers and slew-limit target angle per active camera
        for (int ai = 0; ai < num_active; ++ai) {
            int c = active_idxs[ai];
            int ch_l = std::clamp(ctrl.cam[c].ch_l.load(), 0, hops[c].channels - 1);
            shift_and_append(cams_[c].in_buf[0], hops[c].ch[ch_l]);
            if (hops[c].channels >= 2) {
                int ch_r = std::clamp(ctrl.cam[c].ch_r.load(), 0, hops[c].channels - 1);
                shift_and_append(cams_[c].in_buf[1], hops[c].ch[ch_r]);
            }
            float tgt = ctrl.cam[c].deg.load();
            if (!cams_[c].deg_init) {
                cams_[c].smooth_deg = tgt;
                cams_[c].deg_init = true;
            } else {
                cams_[c].smooth_deg = slew_limit(cams_[c].smooth_deg, tgt, 0.8f);
            }
        }

        auto mode = static_cast<SteerMode>(ctrl.mode.load());
        if (mode == SteerMode::kBypass) {
            int ch_l_p = std::clamp(ctrl.cam[prim].ch_l.load(), 0, hops[prim].channels - 1);
            out_hop = hops[prim].ch[ch_l_p];
            update_telemetry(out_hop, 1.0f, t0, ctrl);
            return;
        }

        // Window and FFT all active channels + track 300-4000 Hz speech-band power for ILD
        for (int ai = 0; ai < num_active; ++ai) {
            int c = active_idxs[ai];
            window_to_fft(cams_[c].in_buf[0], cams_[c].X[0]);
            fft_.transform(cams_[c].X[0], false);
            if (hops[c].channels >= 2) {
                window_to_fft(cams_[c].in_buf[1], cams_[c].X[1]);
                fft_.transform(cams_[c].X[1], false);
            }
            float trim = ctrl.cam[c].level_trim.load();
            float p_inst = 0.0f;
            for (int k = 5; k <= kSrpHi; ++k) p_inst += std::norm(cams_[c].X[0][k]);
            p_inst = (p_inst / static_cast<float>(kSrpHi - 5 + 1)) * (trim * trim);
            cams_[c].ema_pwr = 0.08f * p_inst + 0.92f * cams_[c].ema_pwr;
        }

        // Check active Bloch calibration coverage among directional cameras
        int bloch_idxs[kMaxCams]{};
        int num_bloch = 0;
        if (mode == SteerMode::kBloch || mode == SteerMode::kBlochSep) {
            if (cal_ != nullptr && cal_->valid) {
                for (int di = 0; di < num_dir; ++di) {
                    int c = dir_idxs[di];
                    if (c < static_cast<int>(cal_->cams.size()) && cal_->cams[c].valid) {
                        bloch_idxs[num_bloch++] = c;
                    }
                }
            }
            if (num_bloch == 0) {
                if (!warned_missing_cal_) {
                    std::cerr << "[BLOCH] Warning: no calibrated tables for active directional cameras; falling back to mode=srp\n";
                    warned_missing_cal_ = true;
                }
                mode = SteerMode::kSrp;
            }
        }

        const bool is_bloch = (mode == SteerMode::kBloch || mode == SteerMode::kBlochSep);
        const float floor_g = ctrl.floor_overridden.load()
            ? ctrl.floor_gain.load()
            : (is_bloch ? 0.025f : ctrl.floor_gain.load());
        const bool has_cal_root = (cal_ != nullptr && cal_->valid);

        // Compute 1000-4000 Hz normalized cross-spectra for directional cameras
        constexpr float kAlphaC = 0.08f;
        std::array<std::array<std::complex<float>, kSrpBins>, kMaxCams> U{};
        for (int di = 0; di < num_dir; ++di) {
            int c = dir_idxs[di];
            const bool cal_k = (has_cal_root && c < static_cast<int>(cal_->cams.size()) && cal_->cams[c].valid);
            const float g_flat = ctrl.cam[c].r_inv_gain.load();
            for (int b = 0; b < kSrpBins; ++b) {
                int k = kSrpLo + b;
                float gk = cal_k ? cal_->cams[c].g_inv[k] : g_flat;
                auto c_inst = (cams_[c].X[1][k] * gk) * std::conj(cams_[c].X[0][k]);
                cams_[c].ema_c[b] = kAlphaC * c_inst + (1.0f - kAlphaC) * cams_[c].ema_c[b];
                float mag = std::abs(cams_[c].ema_c[b]) + 1e-12f;
                U[c][b] = cams_[c].ema_c[b] / mag;
            }
        }

        float ild_adj = 0.0f;
        const float ild_w = ctrl.ild_weight.load();
        if (ild_w > 0.0f && num_active >= 2) {
            float p_tgt = cams_[prim].ema_pwr;
            float p_other = 0.0f;
            for (int ai = 0; ai < num_active; ++ai) {
                int ac = active_idxs[ai];
                if (ac != prim && cams_[ac].ema_pwr > p_other) p_other = cams_[ac].ema_pwr;
            }
            float ild_db = std::clamp(10.0f * std::log10((p_tgt + 1e-12f) / (p_other + 1e-12f)), -18.0f, 18.0f);
            ild_adj = ild_w * (ild_db / 12.0f);
        }

        std::array<float, kBins> mask{};
        mask.fill(1.0f);

        if (num_dir == 0) {
            // Mono-only fallback: competitive inter-camera ILD gate favoring primary camera
            if (num_active >= 2) {
                float p_tgt = cams_[prim].ema_pwr;
                float p_other = 0.0f;
                for (int ai = 0; ai < num_active; ++ai) {
                    int ac = active_idxs[ai];
                    if (ac != prim && cams_[ac].ema_pwr > p_other) p_other = cams_[ac].ema_pwr;
                }
                float ild_db = 10.0f * std::log10((p_tgt + 1e-12f) / (p_other + 1e-12f));
                float g_raw = std::clamp(1.0f / (1.0f + std::exp(-0.75f * (ild_db + 2.0f))), floor_g, 1.0f);
                ema_frame_g_ = 0.14f * g_raw + 0.86f * ema_frame_g_;
                mask.fill(std::clamp(ema_frame_g_, floor_g, 1.0f));
            } else {
                ema_frame_g_ = 1.0f;
                mask.fill(1.0f);
            }
        } else if (is_bloch) {
            // Stage 1: Diffuse-debiased 1-4 kHz N-Cam SRP-PHAT
            constexpr float kInvBins = 1.0f / static_cast<float>(kSrpBins);
            float sum_ema_m = 0.0f;
            float min_ema_m = 1e9f;
            float sum_p_out_norm = 0.0f;

            for (int di = 0; di < num_dir; ++di) {
                int c = dir_idxs[di];
                std::array<std::complex<float>, kSrpBins> U_d{};
                for (int b = 0; b < kSrpBins; ++b) {
                    U_d[b] = U[c][b] - 0.22f * cams_[c].grid_u_d[b];
                }
                float p_in = -1.0f, p_out = -1.0f;
                float d_srp = std::clamp(cams_[c].smooth_deg, -45.0f, 45.0f);
                for (int g = 0; g < kGridN; ++g) {
                    float d_ang = std::fabs(grid_deg_[g] - d_srp);
                    bool is_in = (d_ang <= 6.0f);
                    bool is_out = (d_ang >= 16.0f);
                    if (is_in || is_out) {
                        float acc = 0.0f;
                        for (int b = 0; b < kSrpBins; ++b) {
                            acc += U_d[b].real() * cams_[c].grid_e[g][b].real() -
                                   U_d[b].imag() * cams_[c].grid_e[g][b].imag();
                        }
                        acc *= kInvBins;
                        if (is_in && acc > p_in) p_in = acc;
                        if (is_out && acc > p_out) p_out = acc;
                    }
                }
                float ref_c = std::max(0.15f, ctrl.cam[c].srp_ref.load());
                cams_[c].ema_m = 0.08f * ((p_in - p_out) / ref_c) + 0.92f * cams_[c].ema_m;
                sum_ema_m += cams_[c].ema_m;
                if (cams_[c].ema_m < min_ema_m) min_ema_m = cams_[c].ema_m;
                sum_p_out_norm += (p_out / ref_c);
            }

            float mean_ema_m = sum_ema_m / static_cast<float>(num_dir);
            float sc_srp = 0.58f * mean_ema_m + 0.42f * min_ema_m + ild_adj;
            float gate_inst = std::clamp(1.0f / (1.0f + std::exp(-8.5f * (sc_srp + 0.07f))), floor_g, 1.0f);
            ema_g_gate_ = 0.14f * gate_inst + 0.86f * ema_g_gate_;
            ema_frame_g_ = std::clamp(ema_g_gate_, floor_g, 1.0f);

            // Stage 2: Per-bin Stokes/Bloch-Sphere GLRT across 0..8000 Hz
            float w_eff[kMaxCams]{};
            float fb_eff[kMaxCams]{};
            float af_eff[kMaxCams]{};
            float as_eff[kMaxCams]{};
            float sum_w = 0.0f;
            const bool single_v1 = (cal_->version == 1 && num_bloch == 1);
            for (int bi = 0; bi < num_bloch; ++bi) {
                int c = bloch_idxs[bi];
                const auto& cc = cal_->cams[c];
                w_eff[bi] = single_v1 ? 1.0f : cc.weight;
                fb_eff[bi] = single_v1 ? 0.45f : cc.fast_blend;
                af_eff[bi] = single_v1 ? 0.24f : cc.alpha_fast;
                as_eff[bi] = single_v1 ? 0.10f : cc.alpha_slow;
                sum_w += w_eff[bi];
            }
            if (sum_w <= 1e-6f) {
                for (int bi = 0; bi < num_bloch; ++bi) w_eff[bi] = 1.0f;
                sum_w = static_cast<float>(num_bloch);
            }

            std::array<bool, kBlochGrid> in_c{}, out_c{};
            bool any_in = false, any_out = false;
            int best_in_g = 0, best_out_g = 0;
            float min_dist = 1e9f, max_dist = -1.0f;
            for (int g = 0; g < kBlochGrid; ++g) {
                float d_acc = 0.0f;
                for (int bi = 0; bi < num_bloch; ++bi) {
                    int c = bloch_idxs[bi];
                    d_acc += w_eff[bi] * std::fabs(cal_->cams[c].g_u[g] - cams_[c].smooth_deg);
                }
                float dist = d_acc / sum_w;
                if (dist < min_dist) { min_dist = dist; best_in_g = g; }
                if (dist > max_dist) { max_dist = dist; best_out_g = g; }
                if (dist <= 6.5f) { in_c[g] = true; any_in = true; }
                if (dist >= 16.0f) { out_c[g] = true; any_out = true; }
            }
            if (!any_in) in_c[best_in_g] = true;
            if (!any_out) out_c[best_out_g] = true;

            for (int k = 0; k < kBlochKm; ++k) {
                for (int g = 0; g < kBlochGrid; ++g) {
                    if (in_c[g] || out_c[g]) bloch_L_raw_[k][g] = 0.0f;
                }
            }

            for (int bi = 0; bi < num_bloch; ++bi) {
                int c = bloch_idxs[bi];
                const auto& cc = cal_->cams[c];
                auto& cs = cams_[c];
                const float w = w_eff[bi];
                const float fb = fb_eff[bi];
                const float af = af_eff[bi];
                const float as = as_eff[bi];
                for (int k = 0; k < kBlochKm; ++k) {
                    float pl = std::norm(cs.X[0][k]);
                    float pr = std::norm(cs.X[1][k]);
                    auto cb = cs.X[1][k] * std::conj(cs.X[0][k]);

                    cs.ps_l[k] = as * pl + (1.0f - as) * cs.ps_l[k];
                    cs.ps_r[k] = as * pr + (1.0f - as) * cs.ps_r[k];
                    cs.cs[k] = as * cb + (1.0f - as) * cs.cs[k];
                    float inv_s0s = 1.0f / (0.5f * (cs.ps_l[k] + cs.ps_r[k]) + 1e-18f);

                    float z[3];
                    if (fb > 0.0f) {
                        cs.pf_l[k] = af * pl + (1.0f - af) * cs.pf_l[k];
                        cs.pf_r[k] = af * pr + (1.0f - af) * cs.pf_r[k];
                        cs.cf[k] = af * cb + (1.0f - af) * cs.cf[k];
                        float inv_s0f = 1.0f / (0.5f * (cs.pf_l[k] + cs.pf_r[k]) + 1e-18f);
                        float fs1 = 1.0f - fb;
                        z[0] = fb * (cs.cf[k].real() * inv_s0f) + fs1 * (cs.cs[k].real() * inv_s0s);
                        z[1] = fb * (cs.cf[k].imag() * inv_s0f) + fs1 * (cs.cs[k].imag() * inv_s0s);
                        z[2] = fb * (0.5f * (cs.pf_r[k] - cs.pf_l[k]) * inv_s0f) +
                               fs1 * (0.5f * (cs.ps_r[k] - cs.ps_l[k]) * inv_s0s);
                    } else {
                        z[0] = cs.cs[k].real() * inv_s0s;
                        z[1] = cs.cs[k].imag() * inv_s0s;
                        z[2] = 0.5f * (cs.ps_r[k] - cs.ps_l[k]) * inv_s0s;
                    }

                    const auto& Wk = cc.W_kgc[k];
                    const auto& ck = cc.c_kg[k];
                    for (int g = 0; g < kBlochGrid; ++g) {
                        if (!in_c[g] && !out_c[g]) continue;
                        float l_val = z[0] * Wk[g][0] + z[1] * Wk[g][1] + z[2] * Wk[g][2] - ck[g];
                        bloch_L_raw_[k][g] += w * l_val;
                    }
                }
            }

            std::array<float, kBlochKm> z_bin{};
            std::array<float, kBlochKm> sqrt_D{};
            for (int k = 0; k < kBlochKm; ++k) {
                float s_in = -1e9f, s_out = -1e9f;
                int g_in = best_in_g, g_out = best_out_g;
                if (k < 16) {
                    int km1 = std::max(0, k - 1);
                    int kp1 = std::min(kBlochKm - 1, k + 1);
                    for (int g = 0; g < kBlochGrid; ++g) {
                        if (!in_c[g] && !out_c[g]) continue;
                        float v = 0.5f * bloch_L_raw_[km1][g] + bloch_L_raw_[k][g] + 0.5f * bloch_L_raw_[kp1][g];
                        if (in_c[g] && v > s_in) { s_in = v; g_in = g; }
                        if (out_c[g] && v > s_out) { s_out = v; g_out = g; }
                    }
                } else {
                    int km2 = k - 2;
                    int km1 = k - 1;
                    int kp1 = std::min(kBlochKm - 1, k + 1);
                    int kp2 = std::min(kBlochKm - 1, k + 2);
                    for (int g = 0; g < kBlochGrid; ++g) {
                        if (!in_c[g] && !out_c[g]) continue;
                        float v = bloch_L_raw_[km2][g] + bloch_L_raw_[km1][g] + bloch_L_raw_[k][g] +
                                  bloch_L_raw_[kp1][g] + bloch_L_raw_[kp2][g];
                        if (in_c[g] && v > s_in) { s_in = v; g_in = g; }
                        if (out_c[g] && v > s_out) { s_out = v; g_out = g; }
                    }
                }
                int pair_idx = g_in * kBlochGrid + g_out;
                float D_tk = 0.0f;
                for (int bi = 0; bi < num_bloch; ++bi) {
                    int c = bloch_idxs[bi];
                    D_tk += w_eff[bi] * cal_->cams[c].D_kgg[k][pair_idx];
                }
                float sd = std::sqrt(std::max(D_tk, 1e-6f));
                sqrt_D[k] = sd;
                z_bin[k] = (s_in - s_out) / sd;
            }

            constexpr float kTemp = 3.5f;
            constexpr float kBias = 0.28f;
            std::array<float, kBins> M_inst{};
            if (mode == SteerMode::kBlochSep) {
                float srp_clip = std::clamp(sc_srp, -1.2f, 1.2f);
                float srp_z = 2.6f * sc_srp + 2.4f * srp_clip * srp_clip * srp_clip;
                for (int k = 0; k < kBlochKm; ++k) {
                    float joint_z = 0.66f * z_bin[k] + 0.34f * srp_z;
                    float x = std::clamp(kTemp * (joint_z + kBias), -20.0f, 20.0f);
                    M_inst[k] = 1.0f / (1.0f + std::exp(-x));
                }
                M_inst[0] = M_inst[2];
                M_inst[1] = M_inst[2];
                float hi_mean = 0.0f;
                for (int k = 60; k < 95; ++k) hi_mean += M_inst[k];
                hi_mean /= 35.0f;
                for (int k = kBlochKm; k < kBins; ++k) M_inst[k] = hi_mean;
                for (int k = 0; k < kBins; ++k) {
                    float mc = std::clamp(M_inst[k], floor_g, 1.0f);
                    ema_m_bloch_[k] = 0.16f * mc + 0.84f * ema_m_bloch_[k];
                    mask[k] = ema_m_bloch_[k];
                }
            } else {
                float wb_acc = 0.0f;
                for (int k = 12; k <= 67; ++k) {
                    wb_acc += z_bin[k] * std::min(sqrt_D[k], 2.5f);
                }
                float wb_z = (wb_acc / 56.0f) / 1.35f;
                for (int k = 0; k < kBlochKm; ++k) {
                    float joint_z = 0.74f * z_bin[k] + 0.26f * wb_z;
                    float x = std::clamp(kTemp * (joint_z + kBias), -20.0f, 20.0f);
                    M_inst[k] = 1.0f / (1.0f + std::exp(-x));
                }
                M_inst[0] = M_inst[2];
                M_inst[1] = M_inst[2];
                float hi_mean = 0.0f;
                for (int k = 60; k < 95; ++k) hi_mean += M_inst[k];
                hi_mean /= 35.0f;
                for (int k = kBlochKm; k < kBins; ++k) M_inst[k] = hi_mean;
                for (int k = 0; k < kBins; ++k) {
                    float mc = std::clamp(M_inst[k], floor_g, 1.0f);
                    ema_m_bloch_[k] = 0.18f * mc + 0.82f * ema_m_bloch_[k];
                }

                float p_out_norm = sum_p_out_norm / static_cast<float>(num_dir);
                float out_inst = std::clamp((p_out_norm - 0.16f) / 0.24f, 0.0f, 1.0f);
                ema_out_act_ = 0.10f * out_inst + 0.90f * ema_out_act_;
                float gg = std::clamp(ema_g_gate_, 0.0f, 1.0f);
                float w_ov = std::clamp(3.6f * std::pow(gg, 0.75f) * std::pow(1.0f - gg, 0.75f) * ema_out_act_, 0.0f, 1.0f);
                for (int k = 0; k < kBins; ++k) {
                    mask[k] = std::clamp((1.0f - w_ov) * ema_g_gate_ + w_ov * ema_m_bloch_[k], floor_g, 1.0f);
                }
            }
        } else if (mode == SteerMode::kSrp) {
            // N-Cam 1000-4000 Hz SRP-PHAT Competitive Angular Gate
            constexpr float kInvBins = 1.0f / static_cast<float>(kSrpBins);
            float sum_m = 0.0f;
            float min_m = 1e9f;

            for (int di = 0; di < num_dir; ++di) {
                int c = dir_idxs[di];
                float p_in = -1.0f, p_out = -1.0f;
                float deg_c = cams_[c].smooth_deg;
                for (int g = 0; g < kGridN; ++g) {
                    float d_ang = std::fabs(grid_deg_[g] - deg_c);
                    bool is_in = (d_ang <= 6.0f);
                    bool is_out = (d_ang >= 16.0f);
                    if (is_in || is_out) {
                        float acc = 0.0f;
                        for (int b = 0; b < kSrpBins; ++b) {
                            acc += U[c][b].real() * cams_[c].grid_e[g][b].real() -
                                   U[c][b].imag() * cams_[c].grid_e[g][b].imag();
                        }
                        acc *= kInvBins;
                        if (is_in && acc > p_in) p_in = acc;
                        if (is_out && acc > p_out) p_out = acc;
                    }
                }
                float ref_c = std::max(0.15f, ctrl.cam[c].srp_ref.load());
                float m_c = (p_in - p_out) / ref_c;
                sum_m += m_c;
                if (m_c < min_m) min_m = m_c;
            }

            float mean_m = sum_m / static_cast<float>(num_dir);
            float score = 0.55f * mean_m + 0.45f * min_m + ild_adj;
            float g_raw = 1.0f / (1.0f + std::exp(-7.5f * (score + 0.06f)));
            g_raw = std::clamp(g_raw, floor_g, 1.0f);
            ema_frame_g_ = 0.14f * g_raw + 0.86f * ema_frame_g_;
            mask.fill(std::clamp(ema_frame_g_, floor_g, 1.0f));
        } else if (mode == SteerMode::kB2a) {
            // Room-normalized 1000-4000 Hz PHAT alignment mask
            float prod = 1.0f;
            for (int di = 0; di < num_dir; ++di) {
                int c = dir_idxs[di];
                const float d_c = ctrl.cam[c].d_m.load();
                const float o_c = ctrl.cam[c].offset_s.load();
                const float tau_c = (d_c / kSoundSpeed) * std::sin(cams_[c].smooth_deg * kPi / 180.0f) + o_c;
                float acc = 0.0f;
                for (int b = 0; b < kSrpBins; ++b) {
                    float f = freqs_[kSrpLo + b];
                    float p = -2.0f * kPi * f * tau_c;
                    acc += U[c][b].real() * std::cos(p) - U[c][b].imag() * std::sin(p);
                }
                float s_c = acc / static_cast<float>(kSrpBins);
                float ref_c = std::max(0.15f, ctrl.cam[c].srp_ref.load());
                float g_c = std::clamp((s_c - 0.08f) / std::max(0.15f, ref_c - 0.08f), 0.0f, 1.0f);
                prod *= std::max(g_c, 1e-6f);
            }
            float prod_norm = std::pow(std::max(prod, 1e-18f), 2.0f / static_cast<float>(num_dir));
            float g_raw = std::clamp(std::pow(std::max(prod_norm, 1e-6f), 0.85f), floor_g, 1.0f);
            ema_frame_g_ = 0.15f * g_raw + 0.85f * ema_frame_g_;
            mask.fill(std::clamp(ema_frame_g_, floor_g, 1.0f));
        } else {
            // Mode kB6: Subband competitive angle-ratio mask in 1000-4000 Hz
            float tau_dir[kMaxCams]{};
            for (int di = 0; di < num_dir; ++di) {
                int c = dir_idxs[di];
                const float d_c = ctrl.cam[c].d_m.load();
                const float o_c = ctrl.cam[c].offset_s.load();
                tau_dir[di] = (d_c / kSoundSpeed) * std::sin(cams_[c].smooth_deg * kPi / 180.0f) + o_c;
            }
            float sum_llr = 0.0f;
            std::array<float, kSrpBins> bin_g{};
            const float norm_scale = 2.0f / static_cast<float>(num_dir);
            for (int b = 0; b < kSrpBins; ++b) {
                float f = freqs_[kSrpLo + b];
                float sum_diff = 0.0f;
                for (int di = 0; di < num_dir; ++di) {
                    int c = dir_idxs[di];
                    float p = -2.0f * kPi * f * tau_dir[di];
                    float t_c = U[c][b].real() * std::cos(p) - U[c][b].imag() * std::sin(p);
                    float c_max = -1.0f;
                    for (int g = 0; g < kGridN; g += 4) {
                        if (std::fabs(grid_deg_[g] - cams_[c].smooth_deg) >= 18.0f) {
                            float v = U[c][b].real() * cams_[c].grid_e[g][b].real() -
                                      U[c][b].imag() * cams_[c].grid_e[g][b].imag();
                            if (v > c_max) c_max = v;
                        }
                    }
                    sum_diff += (t_c - c_max);
                }
                float llr = norm_scale * sum_diff;
                sum_llr += llr;
                ema_bin_llr_[b] = 0.20f * llr + 0.80f * ema_bin_llr_[b];
                bin_g[b] = 1.0f / (1.0f + std::exp(-4.5f * (ema_bin_llr_[b] + 0.25f)));
            }
            float f_llr = sum_llr / static_cast<float>(kSrpBins);
            float gf = 1.0f / (1.0f + std::exp(-5.0f * (f_llr + 0.25f)));
            ema_frame_g_ = 0.18f * std::clamp(gf, floor_g, 1.0f) + 0.82f * ema_frame_g_;
            mask.fill(std::clamp(ema_frame_g_, floor_g, 1.0f));
            for (int b = 0; b < kSrpBins; ++b) {
                mask[kSrpLo + b] = std::clamp(0.55f * bin_g[b] + 0.45f * ema_frame_g_, floor_g, 1.0f);
            }
        }

        // Render primary camera output (mono pass or calibrated 2-mic DAS) with click-free crossfade
        auto render_cam = [&](int c, int k) -> std::complex<float> {
            float trim = ctrl.cam[c].level_trim.load();
            if (hops[c].channels <= 1) {
                return cams_[c].X[0][k] * trim;
            }
            const float d_c = ctrl.cam[c].d_m.load();
            const float o_c = ctrl.cam[c].offset_s.load();
            const float tau_c = (d_c / kSoundSpeed) * std::sin(cams_[c].smooth_deg * kPi / 180.0f) + o_c;
            const bool cal_k = (has_cal_root && c < static_cast<int>(cal_->cams.size()) && cal_->cams[c].valid);
            const float gk = cal_k ? cal_->cams[c].g_inv[k] : ctrl.cam[c].r_inv_gain.load();
            const float phi = -2.0f * kPi * freqs_[k] * tau_c;
            std::complex<float> steer(std::cos(phi), std::sin(phi));
            return (0.5f * (cams_[c].X[0][k] + (cams_[c].X[1][k] * gk) * steer)) * trim;
        };

        const bool do_xfade = (xfade_rem_ > 0 && xfade_from_prim_ >= 0 &&
                               xfade_from_prim_ < nc && active[xfade_from_prim_]);
        const float xfade_alpha = do_xfade ? (static_cast<float>(9 - xfade_rem_) / 9.0f) : 1.0f;
        if (xfade_rem_ > 0) --xfade_rem_;

        for (int k = 0; k < kBins; ++k) {
            std::complex<float> y = render_cam(prim, k);
            if (do_xfade) {
                std::complex<float> y_old = render_cam(xfade_from_prim_, k);
                y = (1.0f - xfade_alpha) * y_old + xfade_alpha * y;
            }
            Y_[k] = y * mask[k];
            if (k > 0 && k < kNfft / 2) Y_[kNfft - k] = std::conj(Y_[k]);
        }
        Y_[0] = {Y_[0].real(), 0.0f};
        Y_[kNfft / 2] = {Y_[kNfft / 2].real(), 0.0f};

        // IFFT + Asymmetric WOLA synthesis over the final 128 samples (4.0 ms algorithmic delay!)
        fft_.transform(Y_, true);
        constexpr int kHist = kNfft - kSynLen;
        for (int i = 0; i < kHop; ++i) {
            out_hop[i] = ola_tail_[i] + Y_[kHist + i].real() * win_s_[kHist + i];
            ola_tail_[i] = Y_[kHist + kHop + i].real() * win_s_[kHist + kHop + i];
        }

        update_telemetry(out_hop, ema_frame_g_, t0, ctrl);
    }

private:
    struct CamDspState {
        std::array<std::array<float, kNfft>, 2> in_buf{};
        std::array<std::array<std::complex<float>, kNfft>, 2> X{};
        std::array<std::complex<float>, kSrpBins> ema_c{};
        std::array<std::array<std::complex<float>, kSrpBins>, kGridN> grid_e{};
        std::array<std::complex<float>, kSrpBins> grid_u_d{};
        std::array<float, kBlochKm> pf_l{};
        std::array<float, kBlochKm> pf_r{};
        std::array<float, kBlochKm> ps_l{};
        std::array<float, kBlochKm> ps_r{};
        std::array<std::complex<float>, kBlochKm> cf{};
        std::array<std::complex<float>, kBlochKm> cs{};
        float ema_m = 0.0f;
        float ema_pwr = 0.0f;
        float smooth_deg = 0.0f;
        bool deg_init = false;
    };

    static void shift_and_append(std::array<float, kNfft>& buf, const std::array<float, kHop>& hop) {
        std::copy(buf.begin() + kHop, buf.end(), buf.begin());
        std::copy(hop.begin(), hop.end(), buf.begin() + (kNfft - kHop));
    }

    static float slew_limit(float cur, float tgt, float max_step) {
        float diff = tgt - cur;
        if (diff > max_step) return cur + max_step;
        if (diff < -max_step) return cur - max_step;
        return tgt;
    }

    void window_to_fft(const std::array<float, kNfft>& in,
                       std::array<std::complex<float>, kNfft>& out) const {
        for (int n = 0; n < kNfft; ++n) {
            out[n] = {in[n] * win_a_[n], 0.0f};
        }
    }

    void update_telemetry(const std::array<float, kHop>& out_hop, float mask_val,
                          std::chrono::steady_clock::time_point t0, ControlState& ctrl) {
        float e = 0.0f;
        for (float v : out_hop) e += v * v;
        float rms_db = 10.0f * std::log10(e / static_cast<float>(kHop) + 1e-12f);
        auto t1 = std::chrono::steady_clock::now();
        float us = std::chrono::duration<float, std::micro>(t1 - t0).count();
        ctrl.last_mask.store(mask_val);
        ctrl.last_rms_dbfs.store(rms_db);
        ctrl.last_hop_us.store(us);
        ctrl.hops_processed.fetch_add(1);
    }

    FastFFT512 fft_;
    const BlochCalData* cal_ = nullptr;
    std::array<float, kNfft> win_a_{};
    std::array<float, kNfft> win_s_{};
    std::array<float, kBins> freqs_{};
    std::array<float, kGridN> grid_deg_{};
    uint32_t built_cal_ver_ = 0;

    std::array<CamDspState, kMaxCams> cams_{};
    std::array<std::complex<float>, kNfft> Y_{};
    std::array<float, kHop> ola_tail_{};

    std::array<float, kSrpBins> ema_bin_llr_{};
    std::array<std::array<float, kBlochGrid>, kBlochKm> bloch_L_raw_{};
    std::array<float, kBins> ema_m_bloch_{};
    float ema_g_gate_ = 0.0f;
    float ema_out_act_ = 0.0f;
    float ema_frame_g_ = 1.0f;
    int cur_prim_ = -1;
    int xfade_from_prim_ = -1;
    int xfade_rem_ = 0;
    bool warned_missing_cal_ = false;
};

// ---------------- Runtime ALSA Device Auto-Detection ----------------

struct DetectedAlsaDev {
    std::string alsa_name;
    std::string card_id;
    std::string product;
    std::string usb_path;
    std::string vid_pid;
    std::string serial;
    int card = -1;
    int pcm_dev = 0;
    int tier = 99;
    int hw_channels = -1;
    std::string hw_rates;
};

std::string read_trimmed_file(const std::filesystem::path& p) {
    std::ifstream f(p);
    if (!f) return "";
    std::string s;
    std::getline(f, s);
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    return s;
}

std::filesystem::path find_usb_parent_dir(const std::filesystem::path& sys_dev) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path cur = fs::weakly_canonical(sys_dev, ec);
    if (ec || cur.empty()) return {};
    while (true) {
        if (fs::is_regular_file(cur / "idVendor", ec) &&
            fs::is_regular_file(cur / "idProduct", ec)) {
            return cur;
        }
        fs::path parent = cur.parent_path();
        if (parent == cur || parent.empty()) break;
        cur = parent;
    }
    return {};
}

void parse_usb_stream0_capture_ac(int card, int& out_max_ch, std::string& out_rates) {
    out_max_ch = -1;
    out_rates.clear();
    if (card < 0) return;
    std::ifstream ifs("/proc/asound/card" + std::to_string(card) + "/stream0");
    if (!ifs) return;

    bool in_capture = false;
    std::vector<int> rates;
    std::string line;
    while (std::getline(ifs, line)) {
        std::string stripped = trim_copy(line);
        if (stripped.empty()) continue;
        if (stripped == "Capture:") {
            in_capture = true;
            continue;
        }
        if (!line.empty() && !std::isspace(static_cast<unsigned char>(line[0])) &&
            stripped.back() == ':') {
            in_capture = false;
            continue;
        }
        if (!in_capture) continue;

        if (stripped.rfind("Channels:", 0) == 0) {
            int ch = 0;
            if (std::sscanf(stripped.c_str() + 9, "%d", &ch) == 1 && ch > out_max_ch) {
                out_max_ch = ch;
            }
        } else if (stripped.rfind("Rates:", 0) == 0) {
            std::string rhs = trim_copy(stripped.substr(6));
            int lo = 0, hi = 0;
            if (std::sscanf(rhs.c_str(), "%d - %d", &lo, &hi) == 2) {
                if (lo > hi) std::swap(lo, hi);
                constexpr int kStdRates[] = {8000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000};
                rates.push_back(lo);
                rates.push_back(hi);
                for (int sr : kStdRates) {
                    if (sr >= lo && sr <= hi) rates.push_back(sr);
                }
            } else {
                const char* p = rhs.c_str();
                while (*p) {
                    if (std::isdigit(static_cast<unsigned char>(*p))) {
                        char* endp = nullptr;
                        long val = std::strtol(p, &endp, 10);
                        if (val > 0) rates.push_back(static_cast<int>(val));
                        p = endp;
                    } else {
                        ++p;
                    }
                }
            }
        }
    }
    if (!rates.empty()) {
        std::sort(rates.begin(), rates.end());
        rates.erase(std::unique(rates.begin(), rates.end()), rates.end());
        std::ostringstream oss;
        for (size_t i = 0; i < rates.size(); ++i) {
            if (i > 0) oss << ",";
            oss << rates[i];
        }
        out_rates = oss.str();
    }
}

void detect_alsa_devices(std::vector<DetectedAlsaDev>& captures,
                         std::vector<DetectedAlsaDev>& playbacks) {
    namespace fs = std::filesystem;
    captures.clear();
    playbacks.clear();

    std::ifstream pcm("/proc/asound/pcm");
    if (!pcm) return;

    std::vector<int> seen_cap_cards;
    std::string line;
    while (std::getline(pcm, line)) {
        int card = -1, dev = -1;
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        if (std::sscanf(line.c_str(), "%d-%d", &card, &dev) != 2) continue;

        std::string rest = line.substr(colon + 1);
        std::string desc = rest;
        std::string caps = rest;
        size_t c1 = rest.find(':');
        if (c1 != std::string::npos) {
            desc = rest.substr(0, c1);
            size_t c2 = rest.find(':', c1 + 1);
            if (c2 != std::string::npos) caps = rest.substr(c2 + 1);
        }
        std::string caps_low = to_lower_copy(caps);
        bool is_cap = (caps_low.find("capture") != std::string::npos);
        bool is_play = (caps_low.find("playback") != std::string::npos);

        fs::path card_dir = fs::path("/sys/class/sound") / ("card" + std::to_string(card));
        std::string card_id = read_trimmed_file(card_dir / "id");
        if (card_id.empty()) card_id = "card" + std::to_string(card);
        fs::path usb_dir = find_usb_parent_dir(card_dir / "device");
        bool is_usb = !usb_dir.empty();

        std::string vid_pid, usb_path, serial, product = trim_copy(desc);
        if (is_usb) {
            std::string vid = to_lower_copy(read_trimmed_file(usb_dir / "idVendor"));
            std::string pid = to_lower_copy(read_trimmed_file(usb_dir / "idProduct"));
            vid_pid = vid + ":" + pid;
            usb_path = usb_dir.filename().string();
            serial = read_trimmed_file(usb_dir / "serial");
            std::string prod = read_trimmed_file(usb_dir / "product");
            if (!prod.empty()) product = prod;
        }

        if (is_cap && std::find(seen_cap_cards.begin(), seen_cap_cards.end(), card) == seen_cap_cards.end()) {
            seen_cap_cards.push_back(card);
            DetectedAlsaDev d;
            d.alsa_name = "hw:" + std::to_string(card) + "," + std::to_string(dev);
            d.card_id = card_id;
            d.product = product;
            d.usb_path = usb_path;
            d.vid_pid = vid_pid;
            d.serial = serial;
            d.card = card;
            d.pcm_dev = dev;
            parse_usb_stream0_capture_ac(card, d.hw_channels, d.hw_rates);
            if (vid_pid == "046d:085b") d.tier = 0;
            else if (is_usb) d.tier = 1;
            else d.tier = 2;
            captures.push_back(d);
        }

        if (is_play) {
            DetectedAlsaDev d;
            d.alsa_name = "plughw:" + std::to_string(card) + "," + std::to_string(dev);
            d.card_id = card_id;
            d.product = product;
            d.usb_path = usb_path;
            d.vid_pid = vid_pid;
            d.serial = serial;
            d.card = card;
            d.pcm_dev = dev;
            std::string low = to_lower_copy(card_id + " " + desc);
            if (!is_usb && (low.find("headphone") != std::string::npos ||
                            low.find("analog") != std::string::npos ||
                            low.find("bcm2835") != std::string::npos)) {
                d.tier = 0;
            } else if (!is_usb && low.find("hdmi") == std::string::npos) {
                d.tier = 1;
            } else if (!is_usb) {
                d.tier = 2;
            } else {
                d.tier = 3;
            }
            playbacks.push_back(d);
        }
    }

    std::sort(captures.begin(), captures.end(), [](const DetectedAlsaDev& a, const DetectedAlsaDev& b) {
        if (a.tier != b.tier) return a.tier < b.tier;
        if (a.usb_path != b.usb_path) return a.usb_path < b.usb_path;
        if (a.card != b.card) return a.card < b.card;
        return a.pcm_dev < b.pcm_dev;
    });
    std::sort(playbacks.begin(), playbacks.end(), [](const DetectedAlsaDev& a, const DetectedAlsaDev& b) {
        if (a.tier != b.tier) return a.tier < b.tier;
        if (a.card != b.card) return a.card < b.card;
        return a.pcm_dev < b.pcm_dev;
    });
}

void split_csv_tokens(const std::string& s, std::vector<std::string>& out) {
    std::istringstream iss(s);
    std::string tok;
    while (std::getline(iss, tok, ',')) {
        tok = trim_copy(tok);
        if (!tok.empty()) out.push_back(tok);
    }
}

bool parse_cam_index_str(const std::string& s, int& out_0based) {
    std::string low = to_lower_copy(trim_copy(s));
    if (low.rfind("cam", 0) == 0) low = low.substr(3);
    if (low.empty()) return false;
    char* endp = nullptr;
    long v = std::strtol(low.c_str(), &endp, 10);
    if (endp == low.c_str() || *endp != '\0' || v < 1 || v > kMaxCams) return false;
    out_0based = static_cast<int>(v - 1);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string cam1_dev = "auto";
    std::string cam2_dev = "auto";
    bool legacy_cam1_set = false;
    bool legacy_cam2_set = false;
    std::vector<std::string> explicit_live_cams;
    std::string cams_arg;
    int max_cams = kMaxCams;

    std::string out_dev = "auto";
    std::string in_wav1, in_wav2, in_cams_arg, out_wav, cal_file;
    std::vector<std::string> explicit_in_cams;
    int udp_port = 5005;
    int rt_core = -1;
    unsigned int alsa_periods = 2;  // 2 x 64 = 4 ms buffer (low latency!)
    float duration_s = 0.0f;
    bool list_devices = false;
    ControlState ctrl;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };

        if (a == "--cam1") {
            cam1_dev = next_val();
            legacy_cam1_set = true;
        } else if (a == "--cam2") {
            cam2_dev = next_val();
            legacy_cam2_set = true;
        } else if (a == "--cams") {
            cams_arg = next_val();
        } else if (a == "--cam") {
            explicit_live_cams.push_back(next_val());
        } else if (a == "--max-cams") {
            max_cams = std::clamp(std::stoi(next_val()), 1, kMaxCams);
        } else if (a == "--out") {
            out_dev = next_val();
        } else if (a == "--list-devices") {
            list_devices = true;
        } else if (a == "--port") {
            udp_port = std::stoi(next_val());
        } else if (a == "--rt-core") {
            rt_core = std::stoi(next_val());
        } else if (a == "--periods") {
            alsa_periods = static_cast<unsigned int>(std::stoi(next_val()));
        } else if (a == "--primary-cam") {
            std::string p = next_val();
            std::string low = to_lower_copy(p);
            if (low == "auto") {
                ctrl.primary_cam.store(-1);
            } else {
                int idx = -1;
                if (!parse_cam_index_str(p, idx)) {
                    std::cerr << "Invalid --primary-cam: " << p << " (expected auto or 1.." << kMaxCams << ")\n";
                    return 1;
                }
                ctrl.primary_cam.store(idx);
            }
        } else if (a == "--mic-pair") {
            std::string spec = next_val();
            size_t colon = spec.find(':');
            size_t comma = (colon != std::string::npos) ? spec.find(',', colon + 1) : std::string::npos;
            if (colon == std::string::npos || comma == std::string::npos) {
                std::cerr << "Invalid --mic-pair: " << spec << " (expected cam:L,R e.g. 4:0,3)\n";
                return 1;
            }
            int idx = -1;
            if (!parse_cam_index_str(spec.substr(0, colon), idx)) {
                std::cerr << "Invalid camera index in --mic-pair: " << spec << "\n";
                return 1;
            }
            int ch_l = std::clamp(std::stoi(spec.substr(colon + 1, comma - colon - 1)), 0, kMaxMicsPerCam - 1);
            int ch_r = std::clamp(std::stoi(spec.substr(comma + 1)), 0, kMaxMicsPerCam - 1);
            ctrl.cam[idx].ch_l.store(ch_l);
            ctrl.cam[idx].ch_r.store(ch_r);
        } else if (a == "--ild-weight") {
            ctrl.ild_weight.store(std::clamp(std::stof(next_val()), 0.0f, 2.0f));
        } else if (a == "--cam-trim-db") {
            std::vector<float> vals;
            float v = 0.0f;
            while (i + 1 < argc && static_cast<int>(vals.size()) < kMaxCams &&
                   parse_float_token(argv[i + 1], v)) {
                vals.push_back(v);
                ++i;
            }
            if (vals.empty()) {
                std::cerr << "--cam-trim-db expects at least 1 numeric dB value\n";
                return 1;
            }
            for (size_t c = 0; c < vals.size(); ++c) {
                ctrl.cam[c].level_trim.store(std::pow(10.0f, vals[c] / 20.0f));
            }
        } else if (a == "--deg") {
            std::vector<std::pair<float, bool>> vals;
            while (i + 1 < argc && static_cast<int>(vals.size()) < kMaxCams) {
                std::string tok = argv[i + 1];
                if (tok.rfind("--", 0) == 0) break;
                float d = 0.0f;
                bool act = true;
                if (!parse_angle_token(tok, d, act)) break;
                vals.emplace_back(d, act);
                ++i;
            }
            if (vals.empty()) {
                std::cerr << "--deg expects at least 1 angle (or 'off')\n";
                return 1;
            }
            if (vals.size() == 1) {
                for (int c = 0; c < kMaxCams; ++c) {
                    ctrl.cam[c].deg.store(vals[0].first);
                    ctrl.cam[c].angle_active.store(vals[0].second);
                }
            } else {
                for (size_t c = 0; c < vals.size(); ++c) {
                    ctrl.cam[c].deg.store(vals[c].first);
                    ctrl.cam[c].angle_active.store(vals[c].second);
                }
            }
        } else if (a == "--degs") {
            std::vector<std::string> toks;
            split_csv_tokens(next_val(), toks);
            for (size_t c = 0; c < toks.size() && c < static_cast<size_t>(kMaxCams); ++c) {
                float d = 0.0f;
                bool act = true;
                if (!parse_angle_token(toks[c], d, act)) {
                    std::cerr << "Invalid angle in --degs: " << toks[c] << "\n";
                    return 1;
                }
                ctrl.cam[c].deg.store(d);
                ctrl.cam[c].angle_active.store(act);
            }
        } else if (a.rfind("--deg", 0) == 0 && a.size() == 6 &&
                   std::isdigit(static_cast<unsigned char>(a[5]))) {
            int idx = (a[5] - '1');
            if (idx < 0 || idx >= kMaxCams) {
                std::cerr << "Camera angle index out of range: " << a << "\n";
                return 1;
            }
            float d = 0.0f;
            bool act = true;
            std::string tok = next_val();
            if (!parse_angle_token(tok, d, act)) {
                std::cerr << "Invalid angle for " << a << ": " << tok << "\n";
                return 1;
            }
            ctrl.cam[idx].deg.store(d);
            ctrl.cam[idx].angle_active.store(act);
        } else if (a == "--mode") {
            std::string m = next_val();
            if (m == "bypass") ctrl.mode.store(static_cast<int>(SteerMode::kBypass));
            else if (m == "b2a") ctrl.mode.store(static_cast<int>(SteerMode::kB2a));
            else if (m == "srp") ctrl.mode.store(static_cast<int>(SteerMode::kSrp));
            else if (m == "b6") ctrl.mode.store(static_cast<int>(SteerMode::kB6));
            else if (m == "bloch") ctrl.mode.store(static_cast<int>(SteerMode::kBloch));
            else if (m == "bloch_sep") ctrl.mode.store(static_cast<int>(SteerMode::kBlochSep));
            else {
                std::cerr << "Unknown --mode: " << m << " (expected srp|bloch|bloch_sep|b2a|b6|bypass)\n";
                return 1;
            }
        } else if (a == "--cal-file") {
            cal_file = next_val();
        } else if (a == "--floor") {
            ctrl.floor_gain.store(std::clamp(std::stof(next_val()), 0.01f, 0.9f));
            ctrl.floor_overridden.store(true);
        } else if (a == "--d-eff") {
            std::vector<float> vals;
            float v = 0.0f;
            while (i + 1 < argc && static_cast<int>(vals.size()) < kMaxCams &&
                   parse_float_token(argv[i + 1], v)) {
                vals.push_back(v);
                ++i;
            }
            if (vals.empty()) {
                std::cerr << "--d-eff expects at least 1 value\n";
                return 1;
            }
            if (vals.size() == 1) {
                ctrl.cam[0].d_m.store(vals[0]);
                ctrl.cam[1].d_m.store(vals[0]);
                ctrl.cam[0].cal_overridden = true;
                ctrl.cam[1].cal_overridden = true;
            } else {
                for (size_t c = 0; c < vals.size(); ++c) {
                    ctrl.cam[c].d_m.store(vals[c]);
                    ctrl.cam[c].cal_overridden = true;
                }
            }
            ctrl.cal_version.fetch_add(1);
        } else if (a == "--cal-offset-us") {
            std::vector<float> vals;
            float v = 0.0f;
            while (i + 1 < argc && static_cast<int>(vals.size()) < kMaxCams &&
                   parse_float_token(argv[i + 1], v)) {
                vals.push_back(v);
                ++i;
            }
            if (vals.empty()) {
                std::cerr << "--cal-offset-us expects at least 1 value\n";
                return 1;
            }
            if (vals.size() == 1) {
                ctrl.cam[0].offset_s.store(vals[0] * 1e-6f);
                ctrl.cam[1].offset_s.store(vals[0] * 1e-6f);
                ctrl.cam[0].cal_overridden = true;
                ctrl.cam[1].cal_overridden = true;
            } else {
                for (size_t c = 0; c < vals.size(); ++c) {
                    ctrl.cam[c].offset_s.store(vals[c] * 1e-6f);
                    ctrl.cam[c].cal_overridden = true;
                }
            }
            ctrl.cal_version.fetch_add(1);
        } else if (a == "--cal-gain-db") {
            std::vector<float> vals;
            float v = 0.0f;
            while (i + 1 < argc && static_cast<int>(vals.size()) < kMaxCams &&
                   parse_float_token(argv[i + 1], v)) {
                vals.push_back(v);
                ++i;
            }
            if (vals.empty()) {
                std::cerr << "--cal-gain-db expects at least 1 value\n";
                return 1;
            }
            if (vals.size() == 1) {
                float inv = std::pow(10.0f, -vals[0] / 20.0f);
                ctrl.cam[0].r_inv_gain.store(inv);
                ctrl.cam[1].r_inv_gain.store(inv);
                ctrl.cam[0].cal_overridden = true;
                ctrl.cam[1].cal_overridden = true;
            } else {
                for (size_t c = 0; c < vals.size(); ++c) {
                    ctrl.cam[c].r_inv_gain.store(std::pow(10.0f, -vals[c] / 20.0f));
                    ctrl.cam[c].cal_overridden = true;
                }
            }
        } else if (a == "--srp-ref") {
            std::vector<float> vals;
            float v = 0.0f;
            while (i + 1 < argc && static_cast<int>(vals.size()) < kMaxCams &&
                   parse_float_token(argv[i + 1], v)) {
                vals.push_back(v);
                ++i;
            }
            if (vals.empty()) {
                std::cerr << "--srp-ref expects at least 1 value\n";
                return 1;
            }
            if (vals.size() == 1) {
                ctrl.cam[0].srp_ref.store(vals[0]);
                ctrl.cam[1].srp_ref.store(vals[0]);
                ctrl.cam[0].cal_overridden = true;
                ctrl.cam[1].cal_overridden = true;
            } else {
                for (size_t c = 0; c < vals.size(); ++c) {
                    ctrl.cam[c].srp_ref.store(vals[c]);
                    ctrl.cam[c].cal_overridden = true;
                }
            }
        } else if (a == "--duration") {
            duration_s = std::stof(next_val());
        } else if (a == "--in-cam1") {
            in_wav1 = next_val();
        } else if (a == "--in-cam2") {
            in_wav2 = next_val();
        } else if (a == "--in-cams") {
            in_cams_arg = next_val();
        } else if (a == "--in-cam") {
            explicit_in_cams.push_back(next_val());
        } else if (a == "--wav") {
            out_wav = next_val();
        } else if (a == "--help" || a == "-h") {
            std::cout << "Usage: audio_core [options]\n"
                      << "  --cams auto|a,b,...    Comma-separated ALSA capture devices (default: auto = all up to --max-cams)\n"
                      << "  --cam <dev>            Append an ALSA capture device (repeatable)\n"
                      << "  --max-cams 8           Max capture cameras to open in auto mode (1.." << kMaxCams << ")\n"
                      << "  --cam1 / --cam2        Legacy explicit ALSA devices 1 & 2 (or 'auto'/'none')\n"
                      << "  --out auto             ALSA playback dev (default: auto, or 'none')\n"
                      << "  --primary-cam auto|N   Output source camera (auto or 1..N)\n"
                      << "  --mic-pair cam:L,R     Select L/R mic channels inside a multi-mic camera (e.g. 4:0,3)\n"
                      << "  --ild-weight 0.0       Optional inter-camera loudness gating weight (0..2)\n"
                      << "  --cam-trim-db t1 ...   Per-camera gain trim in dB for ILD matching\n"
                      << "  --periods 2            ALSA buffer periods x 64 samples (2 ms/period; default: 2)\n"
                      << "  --rt-core 3            Pin DSP thread to CPU core + attempt SCHED_FIFO\n"
                      << "  --list-devices         Print auto-detected ALSA devices (with ch/rates) and exit\n"
                      << "  --port 5005            UDP control port\n"
                      << "  --mode srp|bloch|bloch_sep|b2a|b6|bypass  Steering mode (default: srp)\n"
                      << "  --cal-file cal.bin     Load calibrated Stokes/Bloch-GLRT binary (v1 or v2)\n"
                      << "  --deg <d> | --degs d1,d2,off,... | --deg1 <d1> .. --deg8 <d8>  Target angles\n"
                      << "  --d-eff d1 [d2 ...]    Calibrated effective capsule spacing in meters\n"
                      << "  --cal-offset-us o1 ... Static zero-angle ITD offsets (us)\n"
                      << "  --cal-gain-db g1 ...   Static FR/FL gain ratios (dB)\n"
                      << "  --srp-ref r1 [r2 ...]  Room on-target 1-4 kHz SRP calibration refs\n"
                      << "  --wav out.wav          Optional mono 32 kHz output WAV\n"
                      << "  --in-cams a.wav,b.wav,... | --in-cam a.wav | --in-cam1 a.wav --in-cam2 b.wav  Offline WAV mode\n"
                      << "  --duration <sec>       Stop after N seconds (live mode)\n";
            return 0;
        }
    }

    if (list_devices) {
        std::vector<DetectedAlsaDev> caps, plays;
        detect_alsa_devices(caps, plays);
        std::cout << "Capture devices (" << caps.size() << "):\n";
        for (size_t i = 0; i < caps.size(); ++i) {
            std::cout << "  cam" << (i + 1) << ": " << caps[i].alsa_name
                      << " (id=" << caps[i].card_id
                      << ", ch=" << (caps[i].hw_channels >= 0 ? std::to_string(caps[i].hw_channels) : "?")
                      << ", rates=[" << (caps[i].hw_rates.empty() ? "n/a" : caps[i].hw_rates) << "]"
                      << ", usb=" << (caps[i].usb_path.empty() ? "n/a" : caps[i].usb_path)
                      << ", vid:pid=" << (caps[i].vid_pid.empty() ? "n/a" : caps[i].vid_pid)
                      << ", serial=" << (caps[i].serial.empty() ? "n/a" : caps[i].serial)
                      << ", product='" << caps[i].product << "')\n";
        }
        std::cout << "Playback devices (" << plays.size() << "):\n";
        for (size_t i = 0; i < plays.size(); ++i) {
            std::cout << "  out" << (i + 1) << ": " << plays[i].alsa_name
                      << " (id=" << plays[i].card_id << ")\n";
        }
        return 0;
    }

    auto bloch_cal = std::make_unique<BlochCalData>();
    if (!cal_file.empty()) {
        if (!load_bloch_cal_file(cal_file, *bloch_cal, ctrl)) {
            return 1;
        }
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    WavWriterMono wav_out;
    if (!out_wav.empty() && !wav_out.open(out_wav, kFs)) {
        std::cerr << "Failed to open output WAV: " << out_wav << "\n";
        return 1;
    }

    auto engine = std::make_unique<SteerEngine>();
    if (bloch_cal->valid) {
        engine->set_bloch_cal(bloch_cal.get());
    }

    // ---------- Offline WAV mode ----------
    std::vector<std::string> wav_paths;
    if (!in_cams_arg.empty()) {
        split_csv_tokens(in_cams_arg, wav_paths);
    } else if (!explicit_in_cams.empty()) {
        wav_paths = explicit_in_cams;
    } else if (!in_wav1.empty()) {
        wav_paths.push_back(in_wav1);
        if (!in_wav2.empty()) wav_paths.push_back(in_wav2);
    }

    if (!wav_paths.empty()) {
        if (static_cast<int>(wav_paths.size()) > kMaxCams) {
            std::cerr << "Too many offline WAVs (" << wav_paths.size() << " > max " << kMaxCams << ")\n";
            return 1;
        }
        const int n_cams = static_cast<int>(wav_paths.size());
        ctrl.num_cams.store(n_cams);

        std::vector<std::vector<CamHop>> cam_hops(n_cams);
        size_t total_hops = SIZE_MAX;
        for (int c = 0; c < n_cams; ++c) {
            int nch = 0;
            if (!read_wav_multich(wav_paths[c], cam_hops[c], nch)) {
                std::cerr << "Failed to read WAV (" << wav_paths[c] << "): expected 16-bit PCM with 1.."
                          << kMaxMicsPerCam << " channels\n";
                return 1;
            }
            ctrl.cam[c].channels.store(nch);
            total_hops = std::min(total_hops, cam_hops[c].size());
        }
        if (total_hops == SIZE_MAX || total_hops == 0) {
            std::cerr << "No audio frames to process.\n";
            return 1;
        }

        std::array<CamHop, kMaxCams> frame_hops{};
        std::array<bool, kMaxCams> frame_has{};
        std::array<float, kHop> out_hop{};

        double sum_sq = 0.0;
        double sum_us = 0.0;
        float max_us = 0.0f;
        for (size_t i = 0; i < total_hops; ++i) {
            for (int c = 0; c < n_cams; ++c) {
                frame_hops[c] = cam_hops[c][i];
                frame_has[c] = true;
            }
            engine->process_hop(frame_hops.data(), frame_has.data(), n_cams, ctrl, out_hop);
            if (!out_wav.empty()) wav_out.write_hop(out_hop.data(), kHop);
            for (float v : out_hop) sum_sq += static_cast<double>(v) * v;
            float u = ctrl.last_hop_us.load();
            sum_us += u;
            if (u > max_us) max_us = u;
        }
        double rms_db = 10.0 * std::log10(sum_sq / (static_cast<double>(total_hops * kHop) + 1e-12) + 1e-18);
        double avg_us = sum_us / std::max<size_t>(total_hops, 1);
        std::cout << "[OFFLINE] cams=" << n_cams
                  << " primary=" << (ctrl.active_primary.load() + 1)
                  << " hops=" << total_hops
                  << " (" << (total_hops * kHop / static_cast<double>(kFs)) << "s, 2ms/hop, 4ms WOLA delay)"
                  << " | rms=" << rms_db << " dBFS"
                  << " | dsp avg=" << avg_us << " us max=" << max_us << " us"
                  << " (budget=2000 us -> " << (avg_us / 20.0) << "% of 1 core)\n";
        return 0;
    }

    // ---------- Live Real-Time ALSA Mode ----------
    std::vector<DetectedAlsaDev> caps, plays;
    detect_alsa_devices(caps, plays);

    std::vector<std::string> cap_devs;
    if (!cams_arg.empty() && to_lower_copy(trim_copy(cams_arg)) != "auto") {
        split_csv_tokens(cams_arg, cap_devs);
    } else if (!explicit_live_cams.empty()) {
        cap_devs = explicit_live_cams;
    } else if (legacy_cam1_set || legacy_cam2_set) {
        cap_devs.push_back(cam1_dev);
        if (cam2_dev != "none") cap_devs.push_back(cam2_dev);
    } else {
        for (size_t c = 0; c < caps.size() && static_cast<int>(c) < max_cams; ++c) {
            cap_devs.push_back(caps[c].alsa_name);
        }
    }

    if (static_cast<int>(cap_devs.size()) > max_cams) {
        cap_devs.resize(static_cast<size_t>(max_cams));
    }

    // Resolve any "auto" entries in cap_devs
    size_t auto_cap_cursor = 0;
    for (size_t c = 0; c < cap_devs.size(); ++c) {
        if (cap_devs[c] == "auto") {
            if (auto_cap_cursor >= caps.size()) {
                if (c == 0) {
                    std::cerr << "Auto-detect failed: no ALSA capture device found.\n";
                    return 1;
                }
                cap_devs.resize(c);
                break;
            }
            cap_devs[c] = caps[auto_cap_cursor++].alsa_name;
        }
    }

    if (cap_devs.empty()) {
        std::cerr << "Auto-detect failed: no ALSA capture device found.\n";
        return 1;
    }

    if (out_dev == "auto") {
        out_dev = !plays.empty() ? plays[0].alsa_name : "default";
    }

    const int n_cams = static_cast<int>(cap_devs.size());
    ctrl.num_cams.store(n_cams);

    // Apply per-slot hardware calibration defaults in live mode so unknown models start neutral
    for (int c = 0; c < n_cams; ++c) {
        if (ctrl.cam[c].cal_overridden) continue;
        const DetectedAlsaDev* det = nullptr;
        for (const auto& d : caps) {
            if (d.alsa_name == cap_devs[c]) {
                det = &d;
                break;
            }
        }
        if (det) {
            if (det->serial == "3DB6DFDF") {
                ctrl.cam[c].d_m.store(0.0846f);
                ctrl.cam[c].offset_s.store(-5.3e-6f);
                ctrl.cam[c].r_inv_gain.store(1.718f);
                ctrl.cam[c].srp_ref.store(0.270f);
            } else if (det->serial == "DFB6DFDF") {
                ctrl.cam[c].d_m.store(0.0703f);
                ctrl.cam[c].offset_s.store(8.6e-6f);
                ctrl.cam[c].r_inv_gain.store(1.302f);
                ctrl.cam[c].srp_ref.store(0.451f);
            } else if (det->vid_pid != "046d:085b" || !det->serial.empty()) {
                ctrl.cam[c].d_m.store(0.075f);
                ctrl.cam[c].offset_s.store(0.0f);
                ctrl.cam[c].r_inv_gain.store(1.0f);
                ctrl.cam[c].srp_ref.store(0.35f);
            }
        }
    }
    ctrl.cal_version.fetch_add(1);

    std::cerr << "[ALSA] cams=" << n_cams << " (";
    for (int c = 0; c < n_cams; ++c) {
        std::cerr << "cam" << (c + 1) << "=" << cap_devs[c] << (c + 1 < n_cams ? ", " : "");
    }
    std::cerr << ") out=" << out_dev << " periods=" << alsa_periods << "x" << kHop
              << " (" << (alsa_periods * 2) << " ms)\n";

    if (rt_core >= 0) try_enable_realtime(rt_core);

    std::vector<std::unique_ptr<HopRing>> rings(static_cast<size_t>(n_cams));
    for (int c = 0; c < n_cams; ++c) {
        rings[c] = std::make_unique<HopRing>(8);
    }

    std::thread udp_thr(udp_control_thread_fn, udp_port, std::ref(ctrl));
    std::vector<std::thread> cap_threads;
    cap_threads.reserve(static_cast<size_t>(n_cams));
    for (int c = 0; c < n_cams; ++c) {
        cap_threads.emplace_back(capture_thread_fn, c, cap_devs[c], alsa_periods,
                                 std::ref(*rings[c]), std::ref(ctrl));
    }

    snd_pcm_t* pcm_out = nullptr;
    unsigned int out_ch = 2;
    if (out_dev != "none") {
        pcm_out = open_alsa_pcm(out_dev, SND_PCM_STREAM_PLAYBACK, 2, kHop, alsa_periods, nullptr, &out_ch);
    }

    std::vector<CamHop> hops(static_cast<size_t>(n_cams));
    std::vector<CamHop> last_hops(static_cast<size_t>(n_cams));
    std::vector<uint32_t> stale_hops(static_cast<size_t>(n_cams), 0);
    std::array<bool, kMaxCams> has_cam{};
    std::array<float, kHop> out_hop{};
    std::array<int16_t, kHop * 2> out_pcm{};

    auto t_start = std::chrono::steady_clock::now();
    auto t_last_log = t_start;
    double sum_us = 0.0;
    uint64_t log_hops = 0;

    while (g_running.load()) {
        if (!rings[0]->pop_wait(hops[0], 50)) continue;
        has_cam[0] = (hops[0].channels >= 1);

        for (int c = 1; c < n_cams; ++c) {
            if (rings[c]->pop_latest_synced(hops[c])) {
                last_hops[c] = hops[c];
                stale_hops[c] = 0;
                has_cam[c] = (hops[c].channels >= 1);
            } else {
                if (stale_hops[c] < 1000u) ++stale_hops[c];
                if (last_hops[c].channels >= 1 && stale_hops[c] < 25u) {
                    hops[c] = last_hops[c];
                    has_cam[c] = true;
                } else {
                    has_cam[c] = false;
                }
            }
        }

        engine->process_hop(hops.data(), has_cam.data(), n_cams, ctrl, out_hop);
        sum_us += ctrl.last_hop_us.load();
        ++log_hops;

        if (!out_wav.empty()) wav_out.write_hop(out_hop.data(), kHop);

        if (pcm_out) {
            if (out_ch == 1) {
                for (int i = 0; i < kHop; ++i) {
                    out_pcm[i] = static_cast<int16_t>(std::lrint(std::clamp(out_hop[i], -0.999f, 0.999f) * 32767.0f));
                }
            } else {
                for (int i = 0; i < kHop; ++i) {
                    int16_t s = static_cast<int16_t>(std::lrint(std::clamp(out_hop[i], -0.999f, 0.999f) * 32767.0f));
                    out_pcm[2 * i] = s;
                    out_pcm[2 * i + 1] = s;
                }
            }
            snd_pcm_sframes_t wr = snd_pcm_writei(pcm_out, out_pcm.data(), kHop);
            if (wr == -EPIPE) {
                ctrl.xruns_out.fetch_add(1);
                snd_pcm_prepare(pcm_out);
            } else if (wr < 0) {
                snd_pcm_recover(pcm_out, static_cast<int>(wr), 1);
            }
        }

        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<float>(now - t_last_log).count() >= 1.0f) {
            double avg_us = sum_us / std::max<uint64_t>(log_hops, 1);
            std::cerr << "[LIVE] cams=" << n_cams
                      << " prim=" << (ctrl.active_primary.load() + 1)
                      << " deg=(";
            for (int c = 0; c < n_cams; ++c) {
                if (c > 0) std::cerr << ",";
                if (ctrl.cam[c].angle_active.load()) std::cerr << ctrl.cam[c].deg.load();
                else std::cerr << "off";
            }
            std::cerr << ") ch=(";
            for (int c = 0; c < n_cams; ++c) {
                if (c > 0) std::cerr << ",";
                std::cerr << ctrl.cam[c].channels.load();
            }
            std::cerr << ") mode=" << ctrl.mode.load()
                      << " mask=" << ctrl.last_mask.load()
                      << " rms=" << ctrl.last_rms_dbfs.load() << " dBFS"
                      << " | dsp=" << avg_us << " us/2ms (" << (avg_us / 20.0) << "% core)"
                      << " | xruns=";
            for (int c = 0; c < n_cams; ++c) std::cerr << ctrl.cam[c].xruns.load() << "/";
            std::cerr << ctrl.xruns_out.load() << " slips=";
            for (int c = 0; c < n_cams; ++c) {
                std::cerr << rings[c]->slips() << (c + 1 < n_cams ? "/" : "");
            }
            std::cerr << "\n";
            sum_us = 0.0;
            log_hops = 0;
            t_last_log = now;
        }

        if (duration_s > 0.0f &&
            std::chrono::duration<float>(now - t_start).count() >= duration_s) {
            g_running.store(false);
        }
    }

    if (pcm_out) snd_pcm_close(pcm_out);
    for (auto& t : cap_threads) {
        if (t.joinable()) t.join();
    }
    if (udp_thr.joinable()) udp_thr.join();
    return 0;
}
