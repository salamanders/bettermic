// Real-time 4-channel dual-webcam audio steering core for Raspberry Pi 3B.
// Reads stereo 32 kHz ALSA capture from two C925e webcams (or offline WAV files),
// runs 256-sample (8 ms window, 4 ms hop) overlap-add steering, and accepts live
// angle commands over UDP (default 127.0.0.1:5005).

#include <alsa/asoundlib.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kFs = 32000;
constexpr int kNfft = 256;       // 8 ms window at 32 kHz (125 Hz/bin)
constexpr int kHop = 128;        // 4 ms hop (50% overlap)
constexpr int kBins = kNfft / 2 + 1;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kSoundSpeed = 343.0f;

std::atomic<bool> g_running{true};

void handle_signal(int) {
    g_running.store(false);
}

// ---------- Lightweight in-place radix-2 FFT (N = 256) ----------
class FastFFT256 {
public:
    FastFFT256() {
        for (int i = 0; i < kNfft; ++i) {
            int rev = 0;
            int x = i;
            for (int b = 0; b < 8; ++b) {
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

// ---------- Bounded stereo hop queue (handles async USB clock slip cleanly) ----------
struct StereoHop {
    std::array<float, kHop> l{};
    std::array<float, kHop> r{};
};

class HopRing {
public:
    explicit HopRing(size_t capacity = 8) : cap_(capacity), buf_(capacity) {}

    void push(const StereoHop& h) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (count_ == cap_) {
                // Drop oldest hop to keep latency bounded under USB clock drift
                head_ = (head_ + 1) % cap_;
                --count_;
                ++slips_;
            }
            buf_[tail_] = h;
            tail_ = (tail_ + 1) % cap_;
            ++count_;
        }
        cv_.notify_one();
    }

    bool pop_wait(StereoHop& out, int timeout_ms = 50) {
        std::unique_lock<std::mutex> lk(mu_);
        if (!cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                          [&] { return count_ > 0 || !g_running.load(); })) {
            return false;
        }
        if (count_ == 0) return false;
        out = buf_[head_];
        head_ = (head_ + 1) % cap_;
        --count_;
        return true;
    }

    // Non-blocking pop for secondary async camera; skips ahead if >2 hops queued
    bool pop_latest_synced(StereoHop& out) {
        std::lock_guard<std::mutex> lk(mu_);
        if (count_ == 0) return false;
        while (count_ > 2) {
            head_ = (head_ + 1) % cap_;
            --count_;
            ++slips_;
        }
        out = buf_[head_];
        head_ = (head_ + 1) % cap_;
        --count_;
        return true;
    }

    uint64_t slips() const { return slips_.load(); }

private:
    size_t cap_;
    std::vector<StereoHop> buf_;
    size_t head_ = 0;
    size_t tail_ = 0;
    size_t count_ = 0;
    std::atomic<uint64_t> slips_{0};
    std::mutex mu_;
    std::condition_variable cv_;
};

// ---------- Lock-free shared steering parameters ----------
enum class SteerMode : int {
    kBypass = 0,
    kB2a = 1,
    kB6 = 2,
};

struct ControlState {
    std::atomic<float> deg_cam1{0.0f};
    std::atomic<float> deg_cam2{0.0f};
    std::atomic<int> mode{static_cast<int>(SteerMode::kB2a)};
    std::atomic<float> floor_gain{0.10f};
    std::atomic<float> mic_spacing_m{0.08f};
    // Static calibration: FR gain trim (linear) and zero-angle delay offset (seconds)
    std::atomic<float> cam1_r_gain{1.0f};
    std::atomic<float> cam2_r_gain{1.0f};
    std::atomic<float> cam1_offset_s{0.0f};
    std::atomic<float> cam2_offset_s{0.0f};

    // Telemetry updated by DSP thread
    std::atomic<float> last_mask{1.0f};
    std::atomic<float> last_rms_dbfs{-90.0f};
    std::atomic<float> last_hop_us{0.0f};
    std::atomic<uint64_t> hops_processed{0};
    std::atomic<uint64_t> xruns_cam1{0};
    std::atomic<uint64_t> xruns_cam2{0};
    std::atomic<uint64_t> xruns_out{0};
};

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

void capture_thread_fn(const std::string& dev, HopRing& ring, std::atomic<uint64_t>& xrun_ctr) {
    snd_pcm_t* pcm = open_alsa_pcm(dev, SND_PCM_STREAM_CAPTURE, kHop, 4);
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

// ---------- Minimal WAV I/O for offline testing & output recording ----------
class WavWriterMono {
public:
    bool open(const std::string& path, uint32_t fs) {
        ofs_.open(path, std::ios::binary);
        if (!ofs_) return false;
        fs_ = fs;
        // Write placeholder 44-byte header
        char hdr[44] = {};
        ofs_.write(hdr, 44);
        return true;
    }

    void write_hop(const float* samples, int count) {
        if (!ofs_) return;
        std::array<int16_t, kHop> pcm{};
        for (int i = 0; i < count; ++i) {
            float v = std::clamp(samples[i], -0.999f, 0.999f);
            pcm[i] = static_cast<int16_t>(std::lrint(v * 32767.0f));
        }
        ofs_.write(reinterpret_cast<const char*>(pcm.data()), count * sizeof(int16_t));
        data_bytes_ += static_cast<uint32_t>(count * sizeof(int16_t));
    }

    void close() {
        if (!ofs_) return;
        uint32_t riff_size = 36 + data_bytes_;
        uint16_t audio_fmt = 1;
        uint16_t channels = 1;
        uint32_t byte_rate = fs_ * 2;
        uint16_t block_align = 2;
        uint16_t bits = 16;
        uint32_t fmt_size = 16;

        ofs_.seekp(0, std::ios::beg);
        ofs_.write("RIFF", 4);
        ofs_.write(reinterpret_cast<const char*>(&riff_size), 4);
        ofs_.write("WAVEfmt ", 8);
        ofs_.write(reinterpret_cast<const char*>(&fmt_size), 4);
        ofs_.write(reinterpret_cast<const char*>(&audio_fmt), 2);
        ofs_.write(reinterpret_cast<const char*>(&channels), 2);
        ofs_.write(reinterpret_cast<const char*>(&fs_), 4);
        ofs_.write(reinterpret_cast<const char*>(&byte_rate), 4);
        ofs_.write(reinterpret_cast<const char*>(&block_align), 2);
        ofs_.write(reinterpret_cast<const char*>(&bits), 2);
        ofs_.write("data", 4);
        ofs_.write(reinterpret_cast<const char*>(&data_bytes_), 4);
        ofs_.close();
    }

    ~WavWriterMono() { close(); }

private:
    std::ofstream ofs_;
    uint32_t fs_ = kFs;
    uint32_t data_bytes_ = 0;
};

bool read_wav_stereo(const std::string& path, std::vector<StereoHop>& hops) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    char riff[12];
    ifs.read(riff, 12);
    if (std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0) return false;

    uint16_t channels = 0;
    uint32_t data_size = 0;
    while (ifs) {
        char id[4];
        uint32_t sz = 0;
        ifs.read(id, 4);
        ifs.read(reinterpret_cast<char*>(&sz), 4);
        if (!ifs) break;
        if (std::memcmp(id, "fmt ", 4) == 0) {
            std::vector<char> fmt(sz);
            ifs.read(fmt.data(), sz);
            std::memcpy(&channels, fmt.data() + 2, 2);
        } else if (std::memcmp(id, "data", 4) == 0) {
            data_size = sz;
            break;
        } else {
            ifs.seekg(sz, std::ios::cur);
        }
    }
    if (channels != 2 || data_size == 0) return false;
    size_t n_frames = data_size / 4;
    std::vector<int16_t> raw(n_frames * 2);
    ifs.read(reinterpret_cast<char*>(raw.data()), n_frames * 4);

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
    timeval tv{0, 100000};  // 100 ms receive timeout for clean shutdown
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
              << " (commands: DEG <d1> [d2], MODE <bypass|b2a|b6>, FLOOR <f>, CAL <g1_db> <g2_db> <o1_us> <o2_us>, STATUS)\n";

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
            else if (m == "b6") ctrl.mode.store(static_cast<int>(SteerMode::kB6));
            else reply = "ERR modes: bypass | b2a | b6\n";
        } else if (cmd == "FLOOR") {
            float fl = 0.1f;
            if (iss >> fl) {
                ctrl.floor_gain.store(std::clamp(fl, 0.02f, 0.9f));
            }
        } else if (cmd == "CAL") {
            float g1_db = 0.0f, g2_db = 0.0f, o1_us = 0.0f, o2_us = 0.0f;
            if (iss >> g1_db >> g2_db >> o1_us >> o2_us) {
                ctrl.cam1_r_gain.store(std::pow(10.0f, g1_db / 20.0f));
                ctrl.cam2_r_gain.store(std::pow(10.0f, g2_db / 20.0f));
                ctrl.cam1_offset_s.store(o1_us * 1e-6f);
                ctrl.cam2_offset_s.store(o2_us * 1e-6f);
            } else {
                reply = "ERR usage: CAL <g1_db> <g2_db> <o1_us> <o2_us>\n";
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

// ---------- Real-time Steering DSP Engine (256-pt STFT, 128-pt hop) ----------
class SteerEngine {
public:
    SteerEngine() {
        // Exact COLA sqrt-Hann window: w[n]^2 + w[n+128]^2 == 1.0
        for (int n = 0; n < kNfft; ++n) {
            win_[n] = std::sin(kPi * (static_cast<float>(n) + 0.5f) / static_cast<float>(kNfft));
        }
        for (int k = 0; k < kBins; ++k) {
            freqs_[k] = static_cast<float>(k) * (static_cast<float>(kFs) / static_cast<float>(kNfft));
        }
    }

    void process_hop(const StereoHop& c1, const StereoHop& c2, bool has_c2,
                     ControlState& ctrl, std::array<float, kHop>& out_hop) {
        auto t0 = std::chrono::steady_clock::now();

        // Shift 256-sample input sliding buffers by kHop (128)
        shift_and_append(in_c1_l_, c1.l);
        shift_and_append(in_c1_r_, c1.r);
        shift_and_append(in_c2_l_, c2.l);
        shift_and_append(in_c2_r_, c2.r);

        // Smooth angle tracking (max ~1.2 deg per 4 ms hop -> ~300 deg/s, avoids clicks)
        smooth_deg1_ = slew_limit(smooth_deg1_, ctrl.deg_cam1.load(), 1.2f);
        smooth_deg2_ = slew_limit(smooth_deg2_, ctrl.deg_cam2.load(), 1.2f);

        const auto mode = static_cast<SteerMode>(ctrl.mode.load());
        const float floor_g = ctrl.floor_gain.load();
        const float d_m = ctrl.mic_spacing_m.load();
        const float g1_r = ctrl.cam1_r_gain.load();
        const float off1 = ctrl.cam1_offset_s.load();
        const float off2 = ctrl.cam2_offset_s.load();

        if (mode == SteerMode::kBypass) {
            // Exact low-latency bypass of Cam 1 FL
            out_hop = c1.l;
            update_telemetry(out_hop, 1.0f, t0, ctrl);
            return;
        }

        // Window and FFT all 4 channels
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

        const float tau1 = (d_m / kSoundSpeed) * std::sin(smooth_deg1_ * kPi / 180.0f) + off1;
        const float tau2 = (d_m / kSoundSpeed) * std::sin(smooth_deg2_ * kPi / 180.0f) + off2;

        // Per-bin steering mask (k = 0..128)
        std::array<float, kBins> mask{};
        mask.fill(1.0f);

        // Coherent mid-speech bins: k = 3..16 -> 375 Hz .. 2000 Hz
        constexpr int kLo = 3;
        constexpr int kHi = 16;

        if (mode == SteerMode::kB2a) {
            constexpr float kSigma = 0.45f;
            float num1 = 0.0f, den1 = 1e-12f;
            float num2 = 0.0f, den2 = 1e-12f;
            for (int k = kLo; k <= kHi; ++k) {
                float p1 = std::norm(X1L_[k]);
                // Sign convention matches gcc_phat(FL, FR): tau > 0 => angle(FR * conj(FL)) = +2*pi*f*tau
                float e1 = phase_err(X1L_[k], X1R_[k], 2.0f * kPi * freqs_[k] * tau1);
                float s1 = std::exp(-0.5f * (e1 / kSigma) * (e1 / kSigma));
                num1 += p1 * s1;
                den1 += p1;

                if (has_c2) {
                    float p2 = std::norm(X2L_[k]);
                    float e2 = phase_err(X2L_[k], X2R_[k], 2.0f * kPi * freqs_[k] * tau2);
                    float s2 = std::exp(-0.5f * (e2 / kSigma) * (e2 / kSigma));
                    num2 += p2 * s2;
                    den2 += p2;
                }
            }
            float g1 = num1 / den1;
            float g2 = has_c2 ? (num2 / den2) : g1;
            float g_raw = std::clamp(std::pow(std::max(g1 * g2, 1e-6f), 1.3f) / 0.72f, floor_g, 1.0f);
            ema_frame_g_ = 0.35f * g_raw + 0.65f * ema_frame_g_;
            mask.fill(std::clamp(ema_frame_g_, floor_g, 1.0f));
        } else {
            // Mode kB6: Competitive angle-ratio mask comparing target angle vs competing angles >= 25 deg away
            constexpr float kSigma = 0.35f;
            constexpr float kScan[5] = {-60.0f, -30.0f, 0.0f, 30.0f, 60.0f};
            float llr_frame_num = 0.0f;
            float llr_frame_den = 1e-12f;
            std::array<float, kBins> bin_g{};
            bin_g.fill(1.0f);

            for (int k = kLo; k <= kHi; ++k) {
                float e1_t = phase_err(X1L_[k], X1R_[k], 2.0f * kPi * freqs_[k] * tau1);
                float ll_t = -0.5f * (e1_t / kSigma) * (e1_t / kSigma);
                if (has_c2) {
                    float e2_t = phase_err(X2L_[k], X2R_[k], 2.0f * kPi * freqs_[k] * tau2);
                    ll_t += -0.5f * (e2_t / kSigma) * (e2_t / kSigma);
                }

                float ll_comp = -1e9f;
                for (float ang : kScan) {
                    if (std::fabs(ang - smooth_deg1_) < 25.0f) continue;
                    float tc1 = (d_m / kSoundSpeed) * std::sin(ang * kPi / 180.0f) + off1;
                    float ec1 = phase_err(X1L_[k], X1R_[k], 2.0f * kPi * freqs_[k] * tc1);
                    float ll_c = -0.5f * (ec1 / kSigma) * (ec1 / kSigma);
                    if (has_c2) {
                        float ang2 = std::clamp(smooth_deg2_ + (ang - smooth_deg1_), -80.0f, 80.0f);
                        float tc2 = (d_m / kSoundSpeed) * std::sin(ang2 * kPi / 180.0f) + off2;
                        float ec2 = phase_err(X2L_[k], X2R_[k], 2.0f * kPi * freqs_[k] * tc2);
                        ll_c += -0.5f * (ec2 / kSigma) * (ec2 / kSigma);
                    }
                    if (ll_c > ll_comp) ll_comp = ll_c;
                }

                float llr = ll_t - ll_comp;
                float pwr = std::norm(X1L_[k]) + (has_c2 ? std::norm(X2L_[k]) : 0.0f);
                llr_frame_num += pwr * llr;
                llr_frame_den += pwr;

                ema_bin_llr_[k] = 0.40f * llr + 0.60f * ema_bin_llr_[k];
                float gb = 1.0f / (1.0f + std::exp(-2.2f * (ema_bin_llr_[k] + 0.15f)));
                bin_g[k] = std::clamp(gb, floor_g, 1.0f);
            }

            float llr_frame = llr_frame_num / llr_frame_den;
            float gf_raw = 1.0f / (1.0f + std::exp(-3.5f * (llr_frame + 0.15f)));
            ema_frame_g_ = 0.35f * std::clamp(gf_raw, floor_g, 1.0f) + 0.65f * ema_frame_g_;

            for (int k = 0; k < kBins; ++k) {
                if (k >= kLo && k <= kHi) {
                    mask[k] = std::clamp(0.5f * bin_g[k] + 0.5f * ema_frame_g_, floor_g, 1.0f);
                } else {
                    mask[k] = std::clamp(ema_frame_g_, floor_g, 1.0f);
                }
            }
        }

        // Apply calibrated 2-mic DAS on Cam1 + computed spatial mask, reconstruct conjugate symmetry
        // Since FR leads FL by +2*pi*f*tau1, multiply FR by exp(-j*2*pi*f*tau1) to align to FL.
        const float das_norm = 1.0f / (1.0f + g1_r);
        for (int k = 0; k < kBins; ++k) {
            float phi = -2.0f * kPi * freqs_[k] * tau1;
            std::complex<float> steer(std::cos(phi), std::sin(phi));
            std::complex<float> y = (X1L_[k] + (X1R_[k] * g1_r) * steer) * das_norm;
            Y_[k] = y * mask[k];
            if (k > 0 && k < kNfft / 2) {
                Y_[kNfft - k] = std::conj(Y_[k]);
            }
        }
        Y_[0] = {Y_[0].real(), 0.0f};
        Y_[kNfft / 2] = {Y_[kNfft / 2].real(), 0.0f};

        // IFFT + sqrt-Hann synthesis window + 50% overlap-add
        fft_.transform(Y_, true);
        for (int i = 0; i < kHop; ++i) {
            out_hop[i] = ola_tail_[i] + Y_[i].real() * win_[i];
            ola_tail_[i] = Y_[i + kHop].real() * win_[i + kHop];
        }

        update_telemetry(out_hop, ema_frame_g_, t0, ctrl);
    }

private:
    static void shift_and_append(std::array<float, kNfft>& buf, const std::array<float, kHop>& hop) {
        std::copy(buf.begin() + kHop, buf.end(), buf.begin());
        std::copy(hop.begin(), hop.end(), buf.begin() + kHop);
    }

    static float slew_limit(float cur, float tgt, float max_step) {
        float diff = tgt - cur;
        if (diff > max_step) return cur + max_step;
        if (diff < -max_step) return cur - max_step;
        return tgt;
    }

    static float phase_err(const std::complex<float>& xl, const std::complex<float>& xr, float tgt_phi) {
        auto cross = xr * std::conj(xl);
        float meas_phi = std::atan2(cross.imag(), cross.real());
        float d = meas_phi - tgt_phi;
        while (d > kPi) d -= 2.0f * kPi;
        while (d < -kPi) d += 2.0f * kPi;
        return d;
    }

    void window_to_fft(const std::array<float, kNfft>& in,
                       std::array<std::complex<float>, kNfft>& out) const {
        for (int n = 0; n < kNfft; ++n) {
            out[n] = {in[n] * win_[n], 0.0f};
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

    FastFFT256 fft_;
    std::array<float, kNfft> win_{};
    std::array<float, kBins> freqs_{};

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

    float smooth_deg1_ = 0.0f;
    float smooth_deg2_ = 0.0f;
    float ema_frame_g_ = 1.0f;
    std::array<float, kBins> ema_bin_llr_{};
};

}  // namespace

int main(int argc, char** argv) {
    std::string cam1_dev = "hw:1,0";
    std::string cam2_dev = "hw:2,0";
    std::string out_dev = "plughw:0,0";
    std::string in_wav1, in_wav2, out_wav;
    int udp_port = 5005;
    float duration_s = 0.0f;  // 0 = run until Ctrl-C
    ControlState ctrl;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            return (i + 1 < argc) ? argv[++i] : "";
        };
        if (a == "--cam1") cam1_dev = next_val();
        else if (a == "--cam2") cam2_dev = next_val();
        else if (a == "--out") out_dev = next_val();
        else if (a == "--port") udp_port = std::stoi(next_val());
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
            else if (m == "b6") ctrl.mode.store(static_cast<int>(SteerMode::kB6));
        } else if (a == "--floor") ctrl.floor_gain.store(std::stof(next_val()));
        else if (a == "--mic-spacing") ctrl.mic_spacing_m.store(std::stof(next_val()));
        else if (a == "--cal-offset-us") {
            float o1 = std::stof(next_val());
            float o2 = (i + 1 < argc && argv[i + 1][0] != '-') ? std::stof(next_val()) : o1;
            ctrl.cam1_offset_s.store(o1 * 1e-6f);
            ctrl.cam2_offset_s.store(o2 * 1e-6f);
        } else if (a == "--duration") duration_s = std::stof(next_val());
        else if (a == "--in-cam1") in_wav1 = next_val();
        else if (a == "--in-cam2") in_wav2 = next_val();
        else if (a == "--wav") out_wav = next_val();
        else if (a == "--help" || a == "-h") {
            std::cout << "Usage: audio_core [options]\n"
                      << "  --cam1 hw:1,0        ALSA capture dev 1\n"
                      << "  --cam2 hw:2,0        ALSA capture dev 2 (or 'none')\n"
                      << "  --out plughw:0,0     ALSA playback dev (or 'none')\n"
                      << "  --port 5005          UDP control port (DEG, MODE, FLOOR, CAL, STATUS)\n"
                      << "  --mode b2a|b6|bypass Initial steering mode (default: b2a)\n"
                      << "  --deg <d>            Initial angle for both cams (-90..90)\n"
                      << "  --deg1 <d> --deg2 <d> Initial per-camera angles\n"
                      << "  --cal-offset-us o1 o2 Static ITD zero offsets in microseconds\n"
                      << "  --wav out.wav        Optional mono 32 kHz output WAV\n"
                      << "  --in-cam1 a.wav --in-cam2 b.wav  Offline WAV test mode\n"
                      << "  --duration <sec>     Stop after N seconds (live mode)\n";
            return 0;
        }
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    WavWriterMono wav_out;
    if (!out_wav.empty() && !wav_out.open(out_wav, kFs)) {
        std::cerr << "Failed to open output WAV: " << out_wav << "\n";
        return 1;
    }

    SteerEngine engine;

    // ---------- Offline WAV mode (fast validation on saved clips) ----------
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
            engine.process_hop(h1[i], has_c2 ? h2[i] : empty_hop, has_c2, ctrl, out_hop);
            if (!out_wav.empty()) wav_out.write_hop(out_hop.data(), kHop);
            for (float v : out_hop) sum_sq += static_cast<double>(v) * v;
            float u = ctrl.last_hop_us.load();
            sum_us += u;
            if (u > max_us) max_us = u;
        }
        double rms_db = 10.0 * std::log10(sum_sq / (static_cast<double>(total_hops * kHop) + 1e-12));
        double avg_us = sum_us / std::max<size_t>(total_hops, 1);
        std::cout << "[OFFLINE] hops=" << total_hops
                  << " (" << (total_hops * kHop / static_cast<double>(kFs)) << "s)"
                  << " | rms=" << rms_db << " dBFS"
                  << " | hop_time avg=" << avg_us << " us max=" << max_us << " us"
                  << " (budget=4000 us -> " << (avg_us / 40.0) << "% of 1 core)\n";
        return 0;
    }

    // ---------- Live Real-Time ALSA Mode ----------
    HopRing ring1(8), ring2(8);
    bool use_cam2 = (cam2_dev != "none");

    std::thread udp_thr(udp_control_thread_fn, udp_port, std::ref(ctrl));
    std::thread cap1_thr(capture_thread_fn, cam1_dev, std::ref(ring1), std::ref(ctrl.xruns_cam1));
    std::thread cap2_thr;
    if (use_cam2) {
        cap2_thr = std::thread(capture_thread_fn, cam2_dev, std::ref(ring2), std::ref(ctrl.xruns_cam2));
    }

    snd_pcm_t* pcm_out = nullptr;
    if (out_dev != "none") {
        pcm_out = open_alsa_pcm(out_dev, SND_PCM_STREAM_PLAYBACK, kHop, 3);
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

        engine.process_hop(h1, h2, got_c2, ctrl, out_hop);
        sum_us += ctrl.last_hop_us.load();
        ++log_hops;

        if (!out_wav.empty()) {
            wav_out.write_hop(out_hop.data(), kHop);
        }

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
                      << " | dsp=" << avg_us << " us/4ms (" << (avg_us / 40.0) << "% core)"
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
