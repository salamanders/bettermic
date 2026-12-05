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
constexpr uint32_t kBlochMagic = 0x424C4348u;
constexpr uint32_t kBlochVersion = 1u;
constexpr int kBlochKm = 129;    // 0..8000 Hz at 62.5 Hz/bin
constexpr int kBlochGrid = 25;   // -45..+45 deg in 3.75 deg steps
constexpr int kBlochPairs = kBlochGrid * kBlochGrid;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kSoundSpeed = 343.0f;

std::atomic<bool> g_running{true};

void handle_signal(int) {
    g_running.store(false);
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

// ---------- Lock-free SPSC stereo hop ring (wait-free producer, futex-backed consumer wait) ----------
struct StereoHop {
    std::array<float, kHop> l{};
    std::array<float, kHop> r{};
};

class HopRing {
public:
    explicit HopRing(size_t min_capacity = 6) {
        size_t cap = 2;
        while (cap < min_capacity) cap <<= 1;
        cap_ = cap;
        mask_ = cap - 1;
        buf_.resize(cap_);
    }

    // Producer-only (single capture thread): wait-free push; drops incoming hop if full.
    void push(const StereoHop& h) {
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
    bool try_pop(StereoHop& out) {
        const uint64_t hd = head_.load(std::memory_order_relaxed);
        const uint64_t t = tail_.load(std::memory_order_acquire);
        if (t == hd) return false;
        out = buf_[hd & mask_];
        head_.store(hd + 1, std::memory_order_release);
        return true;
    }

    // Consumer-only (DSP thread): lock-free pop, parking via private futex only when empty.
    bool pop_wait(StereoHop& out, int timeout_ms = 50) {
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
    bool pop_latest_synced(StereoHop& out) {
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
    std::vector<StereoHop> buf_;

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

struct ControlState {
    std::atomic<float> deg_cam1{0.0f};
    std::atomic<float> deg_cam2{0.0f};
    std::atomic<int> mode{static_cast<int>(SteerMode::kSrp)};
    std::atomic<float> floor_gain{0.04f};
    std::atomic<bool> floor_overridden{false};

    // Per-camera calibrated spacing (m), zero-offset (s), FR/FL linear gain trim, and on-target SRP ref
    std::atomic<float> d_cam1_m{0.0846f};
    std::atomic<float> d_cam2_m{0.0703f};
    std::atomic<float> cam1_offset_s{-5.3e-6f};
    std::atomic<float> cam2_offset_s{8.6e-6f};
    std::atomic<float> cam1_r_inv_gain{1.718f};  // 1 / 10^(-4.70/20) to equalize FR to FL
    std::atomic<float> cam2_r_inv_gain{1.302f};  // 1 / 10^(-2.29/20)
    std::atomic<float> srp_ref1{0.270f};
    std::atomic<float> srp_ref2{0.451f};
    std::atomic<uint32_t> cal_version{1};

    // Telemetry updated by DSP thread
    std::atomic<float> last_mask{1.0f};
    std::atomic<float> last_rms_dbfs{-90.0f};
    std::atomic<float> last_hop_us{0.0f};
    std::atomic<uint64_t> hops_processed{0};
    std::atomic<uint64_t> xruns_cam1{0};
    std::atomic<uint64_t> xruns_cam2{0};
    std::atomic<uint64_t> xruns_out{0};
};

// ---------- Calibrated Stokes/Bloch-Sphere GLRT Tables (loaded from 0-30s binary) ----------
struct BlochCalData {
    bool valid = false;
    float slope1 = 0.0f, off1 = 0.0f, ref1 = 0.27f;
    float slope2 = 0.0f, off2 = 0.0f, ref2 = 0.45f;
    float st_a = 1.0f, st_b = 0.0f;
    std::array<float, kBins> g1_inv{};
    std::array<float, kBins> g2_inv{};
    std::array<float, kBlochGrid> g_u1{};
    std::array<float, kBlochGrid> g_u2{};
    std::array<std::array<std::array<float, 3>, kBlochGrid>, kBlochKm> W1_kgc{};
    std::array<std::array<float, kBlochGrid>, kBlochKm> c1_kg{};
    std::array<std::array<float, kBlochPairs>, kBlochKm> D1_kgg{};
    std::array<std::array<std::array<float, 3>, kBlochGrid>, kBlochKm> W2_kgc{};
    std::array<std::array<float, kBlochGrid>, kBlochKm> c2_kg{};
    std::array<std::array<float, kBlochPairs>, kBlochKm> D2_kgg{};
};

bool load_bloch_cal_file(const std::string& path, BlochCalData& out, ControlState& ctrl) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::cerr << "[CAL] Failed to open calibration file: " << path << "\n";
        return false;
    }
    uint32_t hdr[4] = {0, 0, 0, 0};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || hdr[0] != kBlochMagic || hdr[1] != kBlochVersion ||
        hdr[2] != static_cast<uint32_t>(kBlochKm) || hdr[3] != static_cast<uint32_t>(kBlochGrid)) {
        std::cerr << "[CAL] Invalid header in calibration file: " << path << "\n";
        return false;
    }
    float sc[8] = {};
    ifs.read(reinterpret_cast<char*>(sc), sizeof(sc));
    out.slope1 = sc[0];
    out.off1 = sc[1];
    out.ref1 = std::max(0.15f, sc[2]);
    out.slope2 = sc[3];
    out.off2 = sc[4];
    out.ref2 = std::max(0.15f, sc[5]);
    out.st_a = sc[6];
    out.st_b = sc[7];

    auto read_floats = [&](float* dst, size_t count) -> bool {
        ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count * sizeof(float)));
        if (!ifs) return false;
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(dst[i])) return false;
        }
        return true;
    };

    if (!read_floats(out.g1_inv.data(), kBins) ||
        !read_floats(out.g2_inv.data(), kBins) ||
        !read_floats(out.g_u1.data(), kBlochGrid) ||
        !read_floats(out.g_u2.data(), kBlochGrid) ||
        !read_floats(&out.W1_kgc[0][0][0], kBlochKm * kBlochGrid * 3) ||
        !read_floats(&out.c1_kg[0][0], kBlochKm * kBlochGrid) ||
        !read_floats(&out.D1_kgg[0][0], kBlochKm * kBlochPairs) ||
        !read_floats(&out.W2_kgc[0][0][0], kBlochKm * kBlochGrid * 3) ||
        !read_floats(&out.c2_kg[0][0], kBlochKm * kBlochGrid) ||
        !read_floats(&out.D2_kgg[0][0], kBlochKm * kBlochPairs)) {
        std::cerr << "[CAL] Truncated or non-finite table data in: " << path << "\n";
        return false;
    }

    for (int k = 0; k < kBlochKm; ++k) {
        for (int p = 0; p < kBlochPairs; ++p) {
            if (out.D1_kgg[k][p] <= 0.0f || out.D2_kgg[k][p] <= 0.0f) {
                std::cerr << "[CAL] Non-positive Fisher distance in: " << path << "\n";
                return false;
            }
        }
    }

    out.valid = true;
    ctrl.d_cam1_m.store(out.slope1 * kSoundSpeed);
    ctrl.d_cam2_m.store(out.slope2 * kSoundSpeed);
    ctrl.cam1_offset_s.store(out.off1);
    ctrl.cam2_offset_s.store(out.off2);
    ctrl.srp_ref1.store(out.ref1);
    ctrl.srp_ref2.store(out.ref2);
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
snd_pcm_t* open_alsa_pcm(const std::string& dev, snd_pcm_stream_t stream,
                         unsigned int period_frames, unsigned int periods) {
    snd_pcm_t* pcm = nullptr;
    int err = snd_pcm_open(&pcm, dev.c_str(), stream, 0);
    if (err < 0) {
        std::cerr << "ALSA open failed for " << dev << ": " << snd_strerror(err) << "\n";
        return nullptr;
    }

    snd_pcm_hw_params_t* hw = nullptr;
    snd_pcm_hw_params_alloca(&hw);
    snd_pcm_hw_params_any(pcm, hw);
    snd_pcm_hw_params_set_access(pcm, hw, SND_PCM_ACCESS_RW_INTERLEAVED);
    snd_pcm_hw_params_set_format(pcm, hw, SND_PCM_FORMAT_S16_LE);
    snd_pcm_hw_params_set_channels(pcm, hw, 2);

    unsigned int rate = kFs;
    snd_pcm_hw_params_set_rate_near(pcm, hw, &rate, nullptr);
    snd_pcm_uframes_t period = period_frames;
    snd_pcm_hw_params_set_period_size_near(pcm, hw, &period, nullptr);
    snd_pcm_uframes_t buffer = period * periods;
    snd_pcm_hw_params_set_buffer_size_near(pcm, hw, &buffer);

    err = snd_pcm_hw_params(pcm, hw);
    if (err < 0) {
        std::cerr << "ALSA hw_params failed for " << dev << ": " << snd_strerror(err) << "\n";
        snd_pcm_close(pcm);
        return nullptr;
    }

    snd_pcm_prepare(pcm);
    std::cerr << "[ALSA] Opened " << dev
              << (stream == SND_PCM_STREAM_CAPTURE ? " (capture)" : " (playback)")
              << " rate=" << rate << " period=" << period << " buffer=" << buffer << "\n";
    return pcm;
}

void capture_thread_fn(const std::string& dev, unsigned int periods,
                       HopRing& ring, std::atomic<uint64_t>& xrun_ctr) {
    snd_pcm_t* pcm = open_alsa_pcm(dev, SND_PCM_STREAM_CAPTURE, kHop, periods);
    if (!pcm) {
        g_running.store(false);
        return;
    }
    std::array<int16_t, kHop * 2> raw{};
    StereoHop hop{};
    constexpr float kScale = 1.0f / 32768.0f;

    while (g_running.load()) {
        snd_pcm_sframes_t got = snd_pcm_readi(pcm, raw.data(), kHop);
        if (got == -EPIPE) {
            xrun_ctr.fetch_add(1);
            snd_pcm_prepare(pcm);
            continue;
        } else if (got < 0) {
            got = snd_pcm_recover(pcm, static_cast<int>(got), 1);
            if (got < 0) break;
            continue;
        }
        if (got == kHop) {
            for (int i = 0; i < kHop; ++i) {
                hop.l[i] = static_cast<float>(raw[2 * i]) * kScale;
                hop.r[i] = static_cast<float>(raw[2 * i + 1]) * kScale;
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

bool read_wav_stereo(const std::string& path, std::vector<StereoHop>& hops) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    char hdr[12];
    ifs.read(hdr, 12);
    if (std::memcmp(hdr, "RIFF", 4) != 0 || std::memcmp(hdr + 8, "WAVE", 4) != 0) return false;

    uint16_t channels = 0;
    uint32_t data_size = 0;
    while (ifs) {
        char cid[4];
        uint32_t csz = 0;
        ifs.read(cid, 4);
        ifs.read(reinterpret_cast<char*>(&csz), 4);
        if (!ifs) break;
        if (std::memcmp(cid, "fmt ", 4) == 0) {
            uint16_t fmt = 0;
            ifs.read(reinterpret_cast<char*>(&fmt), 2);
            ifs.read(reinterpret_cast<char*>(&channels), 2);
            ifs.seekg(static_cast<std::streamoff>(csz - 4), std::ios::cur);
        } else if (std::memcmp(cid, "data", 4) == 0) {
            data_size = csz;
            break;
        } else {
            ifs.seekg(static_cast<std::streamoff>(csz), std::ios::cur);
        }
    }
    if (channels != 2 || data_size == 0) return false;
    size_t n_frames = data_size / 4;
    std::vector<int16_t> raw(n_frames * 2);
    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(n_frames * 4));

    size_t n_hops = n_frames / kHop;
    hops.resize(n_hops);
    constexpr float kScale = 1.0f / 32768.0f;
    for (size_t h = 0; h < n_hops; ++h) {
        for (int i = 0; i < kHop; ++i) {
            size_t idx = (h * kHop + i) * 2;
            hops[h].l[i] = static_cast<float>(raw[idx]) * kScale;
            hops[h].r[i] = static_cast<float>(raw[idx + 1]) * kScale;
        }
    }
    return true;
}

// ---------- UDP control server ----------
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
              << " (DEG <d1> [d2], MODE <bypass|b2a|srp|b6|bloch|bloch_sep>, FLOOR <f>, CAL <g1_db> <g2_db> <o1_us> <o2_us>, STATUS)\n";

    char buf[256];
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
            float d1 = 0.0f, d2 = 0.0f;
            if (iss >> d1) {
                if (!(iss >> d2)) d2 = d1;
                d1 = std::clamp(d1, -90.0f, 90.0f);
                d2 = std::clamp(d2, -90.0f, 90.0f);
                ctrl.deg_cam1.store(d1);
                ctrl.deg_cam2.store(d2);
                reply = "OK DEG " + std::to_string(d1) + " " + std::to_string(d2) + "\n";
            } else {
                reply = "ERR usage: DEG <deg1> [deg2]\n";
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
                // g_db = FR/FL in dB (negative if FR quieter); multiply FR by 10^(-g_db/20)
                ctrl.cam1_r_inv_gain.store(std::pow(10.0f, -g1_db / 20.0f));
                ctrl.cam2_r_inv_gain.store(std::pow(10.0f, -g2_db / 20.0f));
                ctrl.cam1_offset_s.store(o1_us * 1e-6f);
                ctrl.cam2_offset_s.store(o2_us * 1e-6f);
                ctrl.cal_version.fetch_add(1);
            } else {
                reply = "ERR usage: CAL <fr_over_fl_1_db> <fr_over_fl_2_db> <o1_us> <o2_us>\n";
            }
        } else if (cmd == "STATUS") {
            std::ostringstream oss;
            oss << "deg1=" << ctrl.deg_cam1.load()
                << " deg2=" << ctrl.deg_cam2.load()
                << " mode=" << ctrl.mode.load()
                << " mask=" << ctrl.last_mask.load()
                << " rms_dbfs=" << ctrl.last_rms_dbfs.load()
                << " hop_us=" << ctrl.last_hop_us.load()
                << " hops=" << ctrl.hops_processed.load()
                << " xruns=" << ctrl.xruns_cam1.load() << "/" << ctrl.xruns_cam2.load()
                << "/" << ctrl.xruns_out.load() << "\n";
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
        const float d1 = ctrl.d_cam1_m.load();
        const float d2 = ctrl.d_cam2_m.load();
        const float o1 = ctrl.cam1_offset_s.load();
        const float o2 = ctrl.cam2_offset_s.load();
        for (int g = 0; g < kGridN; ++g) {
            float s = std::sin(grid_deg_[g] * kPi / 180.0f);
            float t1 = (d1 / kSoundSpeed) * s + o1;
            float t2 = (d2 / kSoundSpeed) * s + o2;
            for (int b = 0; b < kSrpBins; ++b) {
                float f = freqs_[kSrpLo + b];
                float p1 = -2.0f * kPi * f * t1;
                float p2 = -2.0f * kPi * f * t2;
                grid_e1_[g][b] = {std::cos(p1), std::sin(p1)};
                grid_e2_[g][b] = {std::cos(p2), std::sin(p2)};
            }
        }
        constexpr float kInvGrid = 1.0f / static_cast<float>(kGridN);
        for (int b = 0; b < kSrpBins; ++b) {
            std::complex<float> s1{0.0f, 0.0f}, s2{0.0f, 0.0f};
            for (int g = 0; g < kGridN; ++g) {
                s1 += grid_e1_[g][b];
                s2 += grid_e2_[g][b];
            }
            grid_u1_d_[b] = std::conj(s1 * kInvGrid);
            grid_u2_d_[b] = std::conj(s2 * kInvGrid);
        }
    }

    void process_hop(const StereoHop& c1, const StereoHop& c2, bool has_c2,
                     ControlState& ctrl, std::array<float, kHop>& out_hop) {
        auto t0 = std::chrono::steady_clock::now();
        rebuild_grid_if_needed(ctrl);

        shift_and_append(in_c1_l_, c1.l);
        shift_and_append(in_c1_r_, c1.r);
        if (has_c2) {
            shift_and_append(in_c2_l_, c2.l);
            shift_and_append(in_c2_r_, c2.r);
        }

        // Smooth angle tracking (snap on first hop, then max 0.8 deg per 2 ms hop -> 400 deg/s)
        if (!deg_initialized_) {
            smooth_deg1_ = ctrl.deg_cam1.load();
            smooth_deg2_ = ctrl.deg_cam2.load();
            deg_initialized_ = true;
        } else {
            smooth_deg1_ = slew_limit(smooth_deg1_, ctrl.deg_cam1.load(), 0.8f);
            smooth_deg2_ = slew_limit(smooth_deg2_, ctrl.deg_cam2.load(), 0.8f);
        }

        auto mode = static_cast<SteerMode>(ctrl.mode.load());
        if ((mode == SteerMode::kBloch || mode == SteerMode::kBlochSep) &&
            (cal_ == nullptr || !cal_->valid)) {
            if (!warned_missing_cal_) {
                std::cerr << "[BLOCH] Warning: --cal-file not loaded; falling back to mode=srp\n";
                warned_missing_cal_ = true;
            }
            mode = SteerMode::kSrp;
        }
        const bool is_bloch = (mode == SteerMode::kBloch || mode == SteerMode::kBlochSep);
        const float floor_g = ctrl.floor_overridden.load()
            ? ctrl.floor_gain.load()
            : (is_bloch ? 0.025f : ctrl.floor_gain.load());

        if (mode == SteerMode::kBypass) {
            out_hop = has_c2 ? c2.l : c1.l;
            update_telemetry(out_hop, 1.0f, t0, ctrl);
            return;
        }

        // Window and FFT all active channels
        window_to_fft(in_c1_l_, X1L_);
        window_to_fft(in_c1_r_, X1R_);
        fft_.transform(X1L_, false);
        fft_.transform(X1R_, false);
        if (has_c2) {
            window_to_fft(in_c2_l_, X2L_);
            window_to_fft(in_c2_r_, X2R_);
            fft_.transform(X2L_, false);
            fft_.transform(X2R_, false);
        }

        const float d1 = ctrl.d_cam1_m.load();
        const float d2 = ctrl.d_cam2_m.load();
        const float o1 = ctrl.cam1_offset_s.load();
        const float o2 = ctrl.cam2_offset_s.load();
        const float g1_inv = ctrl.cam1_r_inv_gain.load();
        const float g2_inv = ctrl.cam2_r_inv_gain.load();
        const float ref1 = std::max(0.15f, ctrl.srp_ref1.load());
        const float ref2 = std::max(0.15f, ctrl.srp_ref2.load());
        const bool use_cal_bins = (cal_ != nullptr && cal_->valid);

        const float tau1 = (d1 / kSoundSpeed) * std::sin(smooth_deg1_ * kPi / 180.0f) + o1;
        const float tau2 = (d2 / kSoundSpeed) * std::sin(smooth_deg2_ * kPi / 180.0f) + o2;

        // Update 1000-4000 Hz smoothed cross-spectra (causal 25 ms EMA, alpha=0.08 at 2 ms hop)
        constexpr float kAlphaC = 0.08f;
        std::array<std::complex<float>, kSrpBins> U1{}, U2{};
        for (int b = 0; b < kSrpBins; ++b) {
            int k = kSrpLo + b;
            float g1_k = use_cal_bins ? cal_->g1_inv[k] : g1_inv;
            auto c1_inst = (X1R_[k] * g1_k) * std::conj(X1L_[k]);
            ema_c1_[b] = kAlphaC * c1_inst + (1.0f - kAlphaC) * ema_c1_[b];
            float n1 = std::abs(ema_c1_[b]) + 1e-12f;
            U1[b] = ema_c1_[b] / n1;

            if (has_c2) {
                float g2_k = use_cal_bins ? cal_->g2_inv[k] : g2_inv;
                auto c2_inst = (X2R_[k] * g2_k) * std::conj(X2L_[k]);
                ema_c2_[b] = kAlphaC * c2_inst + (1.0f - kAlphaC) * ema_c2_[b];
                float n2 = std::abs(ema_c2_[b]) + 1e-12f;
                U2[b] = ema_c2_[b] / n2;
            }
        }

        std::array<float, kBins> mask{};
        mask.fill(1.0f);

        if (is_bloch) {
            // Stage 1: Diffuse-debiased 1-4 kHz Dual-Cam SRP-PHAT
            std::array<std::complex<float>, kSrpBins> U1_d{}, U2_d{};
            for (int b = 0; b < kSrpBins; ++b) {
                U1_d[b] = U1[b] - 0.22f * grid_u1_d_[b];
                if (has_c2) U2_d[b] = U2[b] - 0.22f * grid_u2_d_[b];
            }

            float p1_in = -1.0f, p1_out = -1.0f;
            float p2_in = -1.0f, p2_out = -1.0f;
            constexpr float kInvBins = 1.0f / static_cast<float>(kSrpBins);
            const float d1_srp = std::clamp(smooth_deg1_, -45.0f, 45.0f);
            const float d2_srp = std::clamp(smooth_deg2_, -45.0f, 45.0f);

            for (int g = 0; g < kGridN; ++g) {
                float d_ang1 = std::fabs(grid_deg_[g] - d1_srp);
                bool in1 = (d_ang1 <= 6.0f);
                bool out1 = (d_ang1 >= 16.0f);
                if (in1 || out1) {
                    float acc1 = 0.0f;
                    for (int b = 0; b < kSrpBins; ++b) {
                        acc1 += U1_d[b].real() * grid_e1_[g][b].real() - U1_d[b].imag() * grid_e1_[g][b].imag();
                    }
                    acc1 *= kInvBins;
                    if (in1 && acc1 > p1_in) p1_in = acc1;
                    if (out1 && acc1 > p1_out) p1_out = acc1;
                }
                if (has_c2) {
                    float d_ang2 = std::fabs(grid_deg_[g] - d2_srp);
                    bool in2 = (d_ang2 <= 6.0f);
                    bool out2 = (d_ang2 >= 16.0f);
                    if (in2 || out2) {
                        float acc2 = 0.0f;
                        for (int b = 0; b < kSrpBins; ++b) {
                            acc2 += U2_d[b].real() * grid_e2_[g][b].real() - U2_d[b].imag() * grid_e2_[g][b].imag();
                        }
                        acc2 *= kInvBins;
                        if (in2 && acc2 > p2_in) p2_in = acc2;
                        if (out2 && acc2 > p2_out) p2_out = acc2;
                    }
                }
            }

            ema_m1_ = 0.08f * ((p1_in - p1_out) / ref1) + 0.92f * ema_m1_;
            float m2_cur = ema_m1_;
            if (has_c2) {
                ema_m2_ = 0.08f * ((p2_in - p2_out) / ref2) + 0.92f * ema_m2_;
                m2_cur = ema_m2_;
            }
            float sc_srp = 0.58f * 0.5f * (ema_m1_ + m2_cur) + 0.42f * std::min(ema_m1_, m2_cur);
            float gate_inst = std::clamp(1.0f / (1.0f + std::exp(-8.5f * (sc_srp + 0.07f))), floor_g, 1.0f);
            ema_g_gate_ = 0.14f * gate_inst + 0.86f * ema_g_gate_;
            ema_frame_g_ = std::clamp(ema_g_gate_, floor_g, 1.0f);

            // Stage 2: Per-bin Stokes/Bloch-Sphere GLRT across 0..8000 Hz
            std::array<bool, kBlochGrid> in_c{}, out_c{};
            bool any_in = false, any_out = false;
            int best_in_g = 0, best_out_g = 0;
            float min_dist = 1e9f, max_dist = -1.0f;
            for (int g = 0; g < kBlochGrid; ++g) {
                float dist = has_c2
                    ? ((0.35f * std::fabs(cal_->g_u1[g] - smooth_deg1_) + std::fabs(cal_->g_u2[g] - smooth_deg2_)) / 1.35f)
                    : std::fabs(cal_->g_u1[g] - smooth_deg1_);
                if (dist < min_dist) { min_dist = dist; best_in_g = g; }
                if (dist > max_dist) { max_dist = dist; best_out_g = g; }
                if (dist <= 6.5f) { in_c[g] = true; any_in = true; }
                if (dist >= 16.0f) { out_c[g] = true; any_out = true; }
            }
            if (!any_in) in_c[best_in_g] = true;
            if (!any_out) out_c[best_out_g] = true;

            for (int k = 0; k < kBlochKm; ++k) {
                float p1l = std::norm(X1L_[k]);
                float p1r = std::norm(X1R_[k]);
                auto c1_b = X1R_[k] * std::conj(X1L_[k]);
                if (has_c2) {
                    bloch_p1s_l_[k] = 0.04f * p1l + 0.96f * bloch_p1s_l_[k];
                    bloch_p1s_r_[k] = 0.04f * p1r + 0.96f * bloch_p1s_r_[k];
                    bloch_c1s_[k] = 0.04f * c1_b + 0.96f * bloch_c1s_[k];
                    float inv_s0_1 = 1.0f / (0.5f * (bloch_p1s_l_[k] + bloch_p1s_r_[k]) + 1e-18f);
                    float z1[3] = {
                        bloch_c1s_[k].real() * inv_s0_1,
                        bloch_c1s_[k].imag() * inv_s0_1,
                        0.5f * (bloch_p1s_r_[k] - bloch_p1s_l_[k]) * inv_s0_1
                    };

                    float p2l = std::norm(X2L_[k]);
                    float p2r = std::norm(X2R_[k]);
                    auto c2_b = X2R_[k] * std::conj(X2L_[k]);
                    bloch_p2f_l_[k] = 0.24f * p2l + 0.76f * bloch_p2f_l_[k];
                    bloch_p2f_r_[k] = 0.24f * p2r + 0.76f * bloch_p2f_r_[k];
                    bloch_c2f_[k] = 0.24f * c2_b + 0.76f * bloch_c2f_[k];
                    float inv_s0_2f = 1.0f / (0.5f * (bloch_p2f_l_[k] + bloch_p2f_r_[k]) + 1e-18f);

                    bloch_p2s_l_[k] = 0.10f * p2l + 0.90f * bloch_p2s_l_[k];
                    bloch_p2s_r_[k] = 0.10f * p2r + 0.90f * bloch_p2s_r_[k];
                    bloch_c2s_[k] = 0.10f * c2_b + 0.90f * bloch_c2s_[k];
                    float inv_s0_2s = 1.0f / (0.5f * (bloch_p2s_l_[k] + bloch_p2s_r_[k]) + 1e-18f);

                    float z2[3] = {
                        0.45f * (bloch_c2f_[k].real() * inv_s0_2f) + 0.55f * (bloch_c2s_[k].real() * inv_s0_2s),
                        0.45f * (bloch_c2f_[k].imag() * inv_s0_2f) + 0.55f * (bloch_c2s_[k].imag() * inv_s0_2s),
                        0.45f * (0.5f * (bloch_p2f_r_[k] - bloch_p2f_l_[k]) * inv_s0_2f) +
                            0.55f * (0.5f * (bloch_p2s_r_[k] - bloch_p2s_l_[k]) * inv_s0_2s)
                    };

                    const auto& W1k = cal_->W1_kgc[k];
                    const auto& c1k = cal_->c1_kg[k];
                    const auto& W2k = cal_->W2_kgc[k];
                    const auto& c2k = cal_->c2_kg[k];
                    for (int g = 0; g < kBlochGrid; ++g) {
                        if (!in_c[g] && !out_c[g]) continue;
                        float l1 = z1[0] * W1k[g][0] + z1[1] * W1k[g][1] + z1[2] * W1k[g][2] - c1k[g];
                        float l2 = z2[0] * W2k[g][0] + z2[1] * W2k[g][1] + z2[2] * W2k[g][2] - c2k[g];
                        bloch_L_raw_[k][g] = 0.35f * l1 + l2;
                    }
                } else {
                    bloch_p2f_l_[k] = 0.24f * p1l + 0.76f * bloch_p2f_l_[k];
                    bloch_p2f_r_[k] = 0.24f * p1r + 0.76f * bloch_p2f_r_[k];
                    bloch_c2f_[k] = 0.24f * c1_b + 0.76f * bloch_c2f_[k];
                    float inv_s0_1f = 1.0f / (0.5f * (bloch_p2f_l_[k] + bloch_p2f_r_[k]) + 1e-18f);

                    bloch_p2s_l_[k] = 0.10f * p1l + 0.90f * bloch_p2s_l_[k];
                    bloch_p2s_r_[k] = 0.10f * p1r + 0.90f * bloch_p2s_r_[k];
                    bloch_c2s_[k] = 0.10f * c1_b + 0.90f * bloch_c2s_[k];
                    float inv_s0_1s = 1.0f / (0.5f * (bloch_p2s_l_[k] + bloch_p2s_r_[k]) + 1e-18f);

                    float z1[3] = {
                        0.45f * (bloch_c2f_[k].real() * inv_s0_1f) + 0.55f * (bloch_c2s_[k].real() * inv_s0_1s),
                        0.45f * (bloch_c2f_[k].imag() * inv_s0_1f) + 0.55f * (bloch_c2s_[k].imag() * inv_s0_1s),
                        0.45f * (0.5f * (bloch_p2f_r_[k] - bloch_p2f_l_[k]) * inv_s0_1f) +
                            0.55f * (0.5f * (bloch_p2s_r_[k] - bloch_p2s_l_[k]) * inv_s0_1s)
                    };
                    const auto& W1k = cal_->W1_kgc[k];
                    const auto& c1k = cal_->c1_kg[k];
                    for (int g = 0; g < kBlochGrid; ++g) {
                        if (!in_c[g] && !out_c[g]) continue;
                        bloch_L_raw_[k][g] = z1[0] * W1k[g][0] + z1[1] * W1k[g][1] + z1[2] * W1k[g][2] - c1k[g];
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
                float D_tk = has_c2
                    ? (0.35f * cal_->D1_kgg[k][pair_idx] + cal_->D2_kgg[k][pair_idx])
                    : cal_->D1_kgg[k][pair_idx];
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

                float p_out_norm = has_c2
                    ? (0.5f * (p1_out / ref1 + p2_out / ref2))
                    : (p1_out / ref1);
                float out_inst = std::clamp((p_out_norm - 0.16f) / 0.24f, 0.0f, 1.0f);
                ema_out_act_ = 0.10f * out_inst + 0.90f * ema_out_act_;
                float gg = std::clamp(ema_g_gate_, 0.0f, 1.0f);
                float w_ov = std::clamp(3.6f * std::pow(gg, 0.75f) * std::pow(1.0f - gg, 0.75f) * ema_out_act_, 0.0f, 1.0f);
                for (int k = 0; k < kBins; ++k) {
                    mask[k] = std::clamp((1.0f - w_ov) * ema_g_gate_ + w_ov * ema_m_bloch_[k], floor_g, 1.0f);
                }
            }
        } else if (mode == SteerMode::kSrp) {
            // Dual-Cam 1000-4000 Hz SRP-PHAT Competitive Angular Gate (our #1 measured winner!)
            float p1_in = -1.0f, p1_out = -1.0f;
            float p2_in = -1.0f, p2_out = -1.0f;
            constexpr float kInvBins = 1.0f / static_cast<float>(kSrpBins);

            for (int g = 0; g < kGridN; ++g) {
                float d_ang1 = std::fabs(grid_deg_[g] - smooth_deg1_);
                bool in1 = (d_ang1 <= 6.0f);
                bool out1 = (d_ang1 >= 16.0f);
                if (in1 || out1) {
                    float acc1 = 0.0f;
                    for (int b = 0; b < kSrpBins; ++b) {
                        acc1 += U1[b].real() * grid_e1_[g][b].real() - U1[b].imag() * grid_e1_[g][b].imag();
                    }
                    acc1 *= kInvBins;
                    if (in1 && acc1 > p1_in) p1_in = acc1;
                    if (out1 && acc1 > p1_out) p1_out = acc1;
                }
                if (has_c2) {
                    float d_ang2 = std::fabs(grid_deg_[g] - smooth_deg2_);
                    bool in2 = (d_ang2 <= 6.0f);
                    bool out2 = (d_ang2 >= 16.0f);
                    if (in2 || out2) {
                        float acc2 = 0.0f;
                        for (int b = 0; b < kSrpBins; ++b) {
                            acc2 += U2[b].real() * grid_e2_[g][b].real() - U2[b].imag() * grid_e2_[g][b].imag();
                        }
                        acc2 *= kInvBins;
                        if (in2 && acc2 > p2_in) p2_in = acc2;
                        if (out2 && acc2 > p2_out) p2_out = acc2;
                    }
                }
            }

            float m1 = (p1_in - p1_out) / ref1;
            float m2 = has_c2 ? ((p2_in - p2_out) / ref2) : m1;
            float score = 0.55f * (0.5f * (m1 + m2)) + 0.45f * std::min(m1, m2);
            float g_raw = 1.0f / (1.0f + std::exp(-7.5f * (score + 0.06f)));
            g_raw = std::clamp(g_raw, floor_g, 1.0f);
            ema_frame_g_ = 0.14f * g_raw + 0.86f * ema_frame_g_;
            mask.fill(std::clamp(ema_frame_g_, floor_g, 1.0f));
        } else if (mode == SteerMode::kB2a) {
            // Room-normalized 1000-4000 Hz PHAT alignment mask
            float acc1 = 0.0f, acc2 = 0.0f;
            for (int b = 0; b < kSrpBins; ++b) {
                float f = freqs_[kSrpLo + b];
                float p1 = -2.0f * kPi * f * tau1;
                acc1 += U1[b].real() * std::cos(p1) - U1[b].imag() * std::sin(p1);
                if (has_c2) {
                    float p2 = -2.0f * kPi * f * tau2;
                    acc2 += U2[b].real() * std::cos(p2) - U2[b].imag() * std::sin(p2);
                }
            }
            float s1 = acc1 / static_cast<float>(kSrpBins);
            float s2 = has_c2 ? (acc2 / static_cast<float>(kSrpBins)) : s1;
            float g1 = std::clamp((s1 - 0.08f) / std::max(0.15f, ref1 - 0.08f), 0.0f, 1.0f);
            float g2 = std::clamp((s2 - 0.08f) / std::max(0.15f, ref2 - 0.08f), 0.0f, 1.0f);
            float g_raw = std::clamp(std::pow(std::max(g1 * g2, 1e-6f), 0.85f), floor_g, 1.0f);
            ema_frame_g_ = 0.15f * g_raw + 0.85f * ema_frame_g_;
            mask.fill(std::clamp(ema_frame_g_, floor_g, 1.0f));
        } else {
            // Mode kB6: Subband competitive angle-ratio mask in 1000-4000 Hz
            float sum_llr = 0.0f;
            std::array<float, kSrpBins> bin_g{};
            for (int b = 0; b < kSrpBins; ++b) {
                float f = freqs_[kSrpLo + b];
                float p1 = -2.0f * kPi * f * tau1;
                float t1 = U1[b].real() * std::cos(p1) - U1[b].imag() * std::sin(p1);
                float t2 = t1;
                if (has_c2) {
                    float p2 = -2.0f * kPi * f * tau2;
                    t2 = U2[b].real() * std::cos(p2) - U2[b].imag() * std::sin(p2);
                }
                float c1_max = -1.0f, c2_max = -1.0f;
                for (int g = 0; g < kGridN; g += 4) {
                    if (std::fabs(grid_deg_[g] - smooth_deg1_) >= 18.0f) {
                        float v1 = U1[b].real() * grid_e1_[g][b].real() - U1[b].imag() * grid_e1_[g][b].imag();
                        if (v1 > c1_max) c1_max = v1;
                    }
                    if (has_c2 && std::fabs(grid_deg_[g] - smooth_deg2_) >= 18.0f) {
                        float v2 = U2[b].real() * grid_e2_[g][b].real() - U2[b].imag() * grid_e2_[g][b].imag();
                        if (v2 > c2_max) c2_max = v2;
                    }
                }
                float llr = (t1 - c1_max) + (has_c2 ? (t2 - c2_max) : (t1 - c1_max));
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

        // Primary output: calibrated 2-mic DAS on Cam 2 (when present, else Cam 1) * spatial mask
        const auto& XL = has_c2 ? X2L_ : X1L_;
        const auto& XR = has_c2 ? X2R_ : X1R_;
        const float g_inv = has_c2 ? g2_inv : g1_inv;
        const float tau_p = has_c2 ? tau2 : tau1;

        for (int k = 0; k < kBins; ++k) {
            float gk = use_cal_bins ? (has_c2 ? cal_->g2_inv[k] : cal_->g1_inv[k]) : g_inv;
            float phi = -2.0f * kPi * freqs_[k] * tau_p;
            std::complex<float> steer(std::cos(phi), std::sin(phi));
            std::complex<float> y = 0.5f * (XL[k] + (XR[k] * gk) * steer);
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
    std::array<std::array<std::complex<float>, kSrpBins>, kGridN> grid_e1_{};
    std::array<std::array<std::complex<float>, kSrpBins>, kGridN> grid_e2_{};
    std::array<std::complex<float>, kSrpBins> grid_u1_d_{};
    std::array<std::complex<float>, kSrpBins> grid_u2_d_{};
    uint32_t built_cal_ver_ = 0;

    std::array<float, kNfft> in_c1_l_{};
    std::array<float, kNfft> in_c1_r_{};
    std::array<float, kNfft> in_c2_l_{};
    std::array<float, kNfft> in_c2_r_{};
    std::array<float, kHop> ola_tail_{};

    std::array<std::complex<float>, kNfft> X1L_{};
    std::array<std::complex<float>, kNfft> X1R_{};
    std::array<std::complex<float>, kNfft> X2L_{};
    std::array<std::complex<float>, kNfft> X2R_{};
    std::array<std::complex<float>, kNfft> Y_{};

    std::array<std::complex<float>, kSrpBins> ema_c1_{};
    std::array<std::complex<float>, kSrpBins> ema_c2_{};
    std::array<float, kSrpBins> ema_bin_llr_{};

    // Stokes/Bloch-Sphere GLRT state (zero dynamic allocations per hop)
    std::array<float, kBlochKm> bloch_p1s_l_{};
    std::array<float, kBlochKm> bloch_p1s_r_{};
    std::array<std::complex<float>, kBlochKm> bloch_c1s_{};
    std::array<float, kBlochKm> bloch_p2f_l_{};
    std::array<float, kBlochKm> bloch_p2f_r_{};
    std::array<std::complex<float>, kBlochKm> bloch_c2f_{};
    std::array<float, kBlochKm> bloch_p2s_l_{};
    std::array<float, kBlochKm> bloch_p2s_r_{};
    std::array<std::complex<float>, kBlochKm> bloch_c2s_{};
    std::array<std::array<float, kBlochGrid>, kBlochKm> bloch_L_raw_{};
    std::array<float, kBins> ema_m_bloch_{};
    float ema_m1_ = 0.0f;
    float ema_m2_ = 0.0f;
    float ema_g_gate_ = 0.0f;
    float ema_out_act_ = 0.0f;

    bool deg_initialized_ = false;
    bool warned_missing_cal_ = false;
    float smooth_deg1_ = 0.0f;
    float smooth_deg2_ = 0.0f;
    float ema_frame_g_ = 1.0f;
};

// ---------------- Runtime ALSA Device Auto-Detection ----------------

struct DetectedAlsaDev {
    std::string alsa_name;
    std::string card_id;
    std::string product;
    std::string usb_path;
    std::string vid_pid;
    int card = -1;
    int pcm_dev = 0;
    int tier = 99;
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

std::string to_lower_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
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

        std::string vid_pid, usb_path, product = desc;
        if (is_usb) {
            std::string vid = to_lower_copy(read_trimmed_file(usb_dir / "idVendor"));
            std::string pid = to_lower_copy(read_trimmed_file(usb_dir / "idProduct"));
            vid_pid = vid + ":" + pid;
            usb_path = usb_dir.filename().string();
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
            d.card = card;
            d.pcm_dev = dev;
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

}  // namespace

int main(int argc, char** argv) {
    std::string cam1_dev = "auto";
    std::string cam2_dev = "auto";
    std::string out_dev = "auto";
    std::string in_wav1, in_wav2, out_wav, cal_file;
    int udp_port = 5005;
    int rt_core = -1;
    unsigned int alsa_periods = 2;  // 2 x 64 = 4 ms buffer (low latency!)
    float duration_s = 0.0f;
    bool list_devices = false;
    ControlState ctrl;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--cam1") cam1_dev = next_val();
        else if (a == "--cam2") cam2_dev = next_val();
        else if (a == "--out") out_dev = next_val();
        else if (a == "--list-devices") list_devices = true;
        else if (a == "--port") udp_port = std::stoi(next_val());
        else if (a == "--rt-core") rt_core = std::stoi(next_val());
        else if (a == "--periods") alsa_periods = static_cast<unsigned int>(std::stoi(next_val()));
        else if (a == "--deg") {
            float d = std::stof(next_val());
            ctrl.deg_cam1.store(d);
            ctrl.deg_cam2.store(d);
        } else if (a == "--deg1") ctrl.deg_cam1.store(std::stof(next_val()));
        else if (a == "--deg2") ctrl.deg_cam2.store(std::stof(next_val()));
        else if (a == "--mode") {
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
        } else if (a == "--cal-file") cal_file = next_val();
        else if (a == "--floor") {
            ctrl.floor_gain.store(std::stof(next_val()));
            ctrl.floor_overridden.store(true);
        }
        else if (a == "--d-eff") {
            float d1 = std::stof(next_val());
            float d2 = (i + 1 < argc && argv[i + 1][0] != '-') ? std::stof(next_val()) : d1;
            ctrl.d_cam1_m.store(d1);
            ctrl.d_cam2_m.store(d2);
            ctrl.cal_version.fetch_add(1);
        } else if (a == "--cal-offset-us") {
            float o1 = std::stof(next_val());
            float o2 = (i + 1 < argc && argv[i + 1][0] != '-') ? std::stof(next_val()) : o1;
            ctrl.cam1_offset_s.store(o1 * 1e-6f);
            ctrl.cam2_offset_s.store(o2 * 1e-6f);
            ctrl.cal_version.fetch_add(1);
        } else if (a == "--cal-gain-db") {
            float g1 = std::stof(next_val());
            float g2 = (i + 1 < argc && argv[i + 1][0] != '-') ? std::stof(next_val()) : g1;
            ctrl.cam1_r_inv_gain.store(std::pow(10.0f, -g1 / 20.0f));
            ctrl.cam2_r_inv_gain.store(std::pow(10.0f, -g2 / 20.0f));
        } else if (a == "--srp-ref") {
            float r1 = std::stof(next_val());
            float r2 = (i + 1 < argc && argv[i + 1][0] != '-') ? std::stof(next_val()) : r1;
            ctrl.srp_ref1.store(r1);
            ctrl.srp_ref2.store(r2);
        } else if (a == "--duration") duration_s = std::stof(next_val());
        else if (a == "--in-cam1") in_wav1 = next_val();
        else if (a == "--in-cam2") in_wav2 = next_val();
        else if (a == "--wav") out_wav = next_val();
        else if (a == "--help" || a == "-h") {
            std::cout << "Usage: audio_core [options]\n"
                      << "  --cam1 auto            ALSA capture dev 1 (default: auto)\n"
                      << "  --cam2 auto            ALSA capture dev 2 (default: auto, or 'none')\n"
                      << "  --out auto             ALSA playback dev (default: auto, or 'none')\n"
                      << "  --periods 2            ALSA buffer periods x 64 samples (2 ms/period; default: 2)\n"
                      << "  --rt-core 3            Pin DSP thread to CPU core + attempt SCHED_FIFO\n"
                      << "  --list-devices         Print auto-detected ALSA devices and exit\n"
                      << "  --port 5005            UDP control port\n"
                      << "  --mode srp|bloch|bloch_sep|b2a|b6|bypass  Steering mode (default: srp)\n"
                      << "  --cal-file cal.bin     Load 0-30s calibrated Stokes/Bloch-GLRT binary\n"
                      << "  --deg <d> | --deg1 <d1> --deg2 <d2>  Target angles (-90..90)\n"
                      << "  --d-eff d1 [d2]        Calibrated effective capsule spacing in meters\n"
                      << "  --cal-offset-us o1 o2  Static zero-angle ITD offsets (us)\n"
                      << "  --cal-gain-db g1 g2    Static FR/FL gain ratios (dB)\n"
                      << "  --srp-ref r1 r2        Room on-target 1-4 kHz SRP calibration refs\n"
                      << "  --wav out.wav          Optional mono 32 kHz output WAV\n"
                      << "  --in-cam1 a.wav --in-cam2 b.wav  Offline WAV test mode\n"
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
                      << ", usb=" << (caps[i].usb_path.empty() ? "n/a" : caps[i].usb_path)
                      << ", vid:pid=" << (caps[i].vid_pid.empty() ? "n/a" : caps[i].vid_pid)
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
    if (!in_wav1.empty()) {
        std::vector<StereoHop> h1, h2;
        if (!read_wav_stereo(in_wav1, h1)) {
            std::cerr << "Failed to read stereo WAV: " << in_wav1 << "\n";
            return 1;
        }
        bool has_c2 = (!in_wav2.empty() && read_wav_stereo(in_wav2, h2));
        size_t total_hops = has_c2 ? std::min(h1.size(), h2.size()) : h1.size();
        StereoHop empty_hop{};
        std::array<float, kHop> out_hop{};

        double sum_sq = 0.0;
        double sum_us = 0.0;
        float max_us = 0.0f;
        for (size_t i = 0; i < total_hops; ++i) {
            engine->process_hop(h1[i], has_c2 ? h2[i] : empty_hop, has_c2, ctrl, out_hop);
            if (!out_wav.empty()) wav_out.write_hop(out_hop.data(), kHop);
            for (float v : out_hop) sum_sq += static_cast<double>(v) * v;
            float u = ctrl.last_hop_us.load();
            sum_us += u;
            if (u > max_us) max_us = u;
        }
        double rms_db = 10.0 * std::log10(sum_sq / (static_cast<double>(total_hops * kHop) + 1e-12) + 1e-18);
        double avg_us = sum_us / std::max<size_t>(total_hops, 1);
        std::cout << "[OFFLINE] hops=" << total_hops
                  << " (" << (total_hops * kHop / static_cast<double>(kFs)) << "s, 2ms/hop, 4ms WOLA delay)"
                  << " | rms=" << rms_db << " dBFS"
                  << " | dsp avg=" << avg_us << " us max=" << max_us << " us"
                  << " (budget=2000 us -> " << (avg_us / 20.0) << "% of 1 core)\n";
        return 0;
    }

    // ---------- Live Real-Time ALSA Mode ----------
    if (cam1_dev == "auto" || cam2_dev == "auto" || out_dev == "auto") {
        std::vector<DetectedAlsaDev> caps, plays;
        detect_alsa_devices(caps, plays);
        if (cam1_dev == "auto") {
            if (caps.empty()) {
                std::cerr << "Auto-detect failed: no ALSA capture device found.\n";
                return 1;
            }
            cam1_dev = caps[0].alsa_name;
        }
        if (cam2_dev == "auto") cam2_dev = (caps.size() >= 2) ? caps[1].alsa_name : "none";
        if (out_dev == "auto") out_dev = !plays.empty() ? plays[0].alsa_name : "default";
    }
    std::cerr << "[ALSA] cam1=" << cam1_dev << " cam2=" << cam2_dev << " out=" << out_dev
              << " periods=" << alsa_periods << "x" << kHop << " (" << (alsa_periods * 2) << " ms)\n";

    if (rt_core >= 0) try_enable_realtime(rt_core);

    HopRing ring1(6), ring2(6);
    bool use_cam2 = (cam2_dev != "none");

    std::thread udp_thr(udp_control_thread_fn, udp_port, std::ref(ctrl));
    std::thread cap1_thr(capture_thread_fn, cam1_dev, alsa_periods, std::ref(ring1), std::ref(ctrl.xruns_cam1));
    std::thread cap2_thr;
    if (use_cam2) {
        cap2_thr = std::thread(capture_thread_fn, cam2_dev, alsa_periods, std::ref(ring2), std::ref(ctrl.xruns_cam2));
    }

    snd_pcm_t* pcm_out = nullptr;
    if (out_dev != "none") {
        pcm_out = open_alsa_pcm(out_dev, SND_PCM_STREAM_PLAYBACK, kHop, alsa_periods);
    }

    StereoHop h1{}, h2{}, last_h2{};
    std::array<float, kHop> out_hop{};
    std::array<int16_t, kHop * 2> out_pcm{};

    auto t_start = std::chrono::steady_clock::now();
    auto t_last_log = t_start;
    double sum_us = 0.0;
    uint64_t log_hops = 0;

    while (g_running.load()) {
        if (!ring1.pop_wait(h1, 50)) continue;
        bool got_c2 = false;
        if (use_cam2) {
            if (ring2.pop_latest_synced(h2)) {
                last_h2 = h2;
                got_c2 = true;
            } else {
                h2 = last_h2;
                got_c2 = (ctrl.hops_processed.load() > 4);
            }
        }

        engine->process_hop(h1, h2, got_c2, ctrl, out_hop);
        sum_us += ctrl.last_hop_us.load();
        ++log_hops;

        if (!out_wav.empty()) wav_out.write_hop(out_hop.data(), kHop);

        if (pcm_out) {
            for (int i = 0; i < kHop; ++i) {
                int16_t s = static_cast<int16_t>(std::lrint(std::clamp(out_hop[i], -0.999f, 0.999f) * 32767.0f));
                out_pcm[2 * i] = s;
                out_pcm[2 * i + 1] = s;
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
            std::cerr << "[LIVE] deg=(" << ctrl.deg_cam1.load() << "," << ctrl.deg_cam2.load() << ")"
                      << " mode=" << ctrl.mode.load()
                      << " mask=" << ctrl.last_mask.load()
                      << " rms=" << ctrl.last_rms_dbfs.load() << " dBFS"
                      << " | dsp=" << avg_us << " us/2ms (" << (avg_us / 20.0) << "% core)"
                      << " | xruns=" << ctrl.xruns_cam1.load() << "/" << ctrl.xruns_cam2.load()
                      << "/" << ctrl.xruns_out.load()
                      << " slips=" << ring1.slips() << "/" << ring2.slips() << "\n";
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
    if (cap1_thr.joinable()) cap1_thr.join();
    if (cap2_thr.joinable()) cap2_thr.join();
    if (udp_thr.joinable()) udp_thr.join();
    return 0;
}
