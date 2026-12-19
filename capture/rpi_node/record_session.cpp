// Synchronized raw 4-channel audio + low-overhead video recorder for BetterMic.
//
// Captures:
//   - cam1.wav, cam2.wav: untouched 32 kHz S16_LE stereo PCM via ALSA hw:X,Y
//   - cam1_audio_ts.csv, cam2_audio_ts.csv: ALSA monotonic DMA timestamps (sample_idx, t_mono_s)
//   - cam1_video.mjpg / cam1_video.yuyv (and cam2_*): raw V4L2 MMAP frames (e.g. 640x360 MJPG @ 10 fps or 160x90 YUYV @ 5 fps)
//   - cam1_video_ts.csv, cam2_video_ts.csv: V4L2 monotonic frame timestamps (+ byte_offset,byte_size for MJPG)
//   - meta.json: hardware IDs, serials, gains, RMS/peak dBFS, Xruns, measured STO (ms), SRO (ppm), and guided cues

#include <alsa/asoundlib.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr unsigned int kDefaultSampleRate = 32000;
constexpr unsigned int kPeriodFrames = 256;  // 8 ms chunks for clean timestamp logging
constexpr unsigned int kPeriods = 4;

std::atomic<bool> g_running{true};

void handle_signal(int) {
    g_running.store(false);
}

struct PairedWebcam {
    std::string name;
    std::string alsa_dev;
    std::string video_dev;
    std::string card_id;
    std::string usb_path;
    std::string vid_pid;
    std::string serial;
    std::string product;
    int card = -1;
    int pcm_dev = 0;
    int tier = 99;
    int hw_channels = -1;     // 0 = no audio, -1 = unknown, >=1 = from stream0
    std::string hw_rates;
    bool record_video = false;
};

std::string read_trimmed(const std::filesystem::path& p) {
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

std::string trim_copy(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::filesystem::path find_usb_parent(const std::filesystem::path& sys_dev) {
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

void parse_usb_stream0_capture(int card, int& out_max_ch, std::string& out_rates) {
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

std::vector<PairedWebcam> detect_paired_webcams() {
    namespace fs = std::filesystem;
    std::vector<PairedWebcam> out;

    struct VideoNodeInfo {
        std::string usb_key;
        fs::path usb_dir;
        int num = 9999;
        std::string dev_node;
        std::string v4l_name;
    };

    // Scan primary V4L2 nodes (index == 0) mapped by USB parent directory
    std::vector<VideoNodeInfo> usb_videos;
    std::error_code ec;
    if (fs::is_directory("/sys/class/video4linux", ec)) {
        for (const auto& entry : fs::directory_iterator("/sys/class/video4linux", ec)) {
            std::string vname = entry.path().filename().string();
            if (vname.rfind("video", 0) != 0) continue;
            std::string idx = read_trimmed(entry.path() / "index");
            if (!idx.empty() && idx != "0") continue;
            fs::path usb = find_usb_parent(entry.path() / "device");
            if (usb.empty()) continue;
            int num = 9999;
            try { num = std::stoi(vname.substr(5)); } catch (...) {}
            std::string key = usb.string();
            std::string node = "/dev/" + vname;
            std::string label = read_trimmed(entry.path() / "name");
            if (label.empty()) label = vname;
            bool found = false;
            for (auto& kv : usb_videos) {
                if (kv.usb_key == key) {
                    if (num < kv.num) {
                        kv.num = num;
                        kv.dev_node = node;
                        kv.v4l_name = label;
                    }
                    found = true;
                    break;
                }
            }
            if (!found) {
                usb_videos.push_back({key, usb, num, node, label});
            }
        }
    }

    std::vector<std::string> matched_usb_keys;
    std::ifstream pcm("/proc/asound/pcm");
    if (pcm) {
        std::vector<int> seen_cards;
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
            if (to_lower_copy(caps).find("capture") == std::string::npos) continue;
            if (std::find(seen_cards.begin(), seen_cards.end(), card) != seen_cards.end()) continue;
            seen_cards.push_back(card);

            fs::path card_dir = fs::path("/sys/class/sound") / ("card" + std::to_string(card));
            std::string card_id = read_trimmed(card_dir / "id");
            if (card_id.empty()) card_id = "card" + std::to_string(card);
            fs::path usb = find_usb_parent(card_dir / "device");

            PairedWebcam w;
            w.alsa_dev = "hw:" + std::to_string(card) + "," + std::to_string(dev);
            w.card_id = card_id;
            w.card = card;
            w.pcm_dev = dev;
            w.product = trim_copy(desc);
            parse_usb_stream0_capture(card, w.hw_channels, w.hw_rates);

            if (!usb.empty()) {
                std::string usb_key = usb.string();
                std::string vid = to_lower_copy(read_trimmed(usb / "idVendor"));
                std::string pid = to_lower_copy(read_trimmed(usb / "idProduct"));
                w.vid_pid = vid + ":" + pid;
                w.usb_path = usb.filename().string();
                w.serial = read_trimmed(usb / "serial");
                std::string prod = read_trimmed(usb / "product");
                if (!prod.empty()) w.product = prod;
                for (const auto& kv : usb_videos) {
                    if (kv.usb_key == usb_key) {
                        w.video_dev = kv.dev_node;
                        matched_usb_keys.push_back(usb_key);
                        break;
                    }
                }
                if (w.vid_pid == "046d:085b") w.tier = 0;
                else if (!w.video_dev.empty()) w.tier = 1;
                else w.tier = 2;
            } else {
                w.tier = 4;
            }
            out.push_back(w);
        }
    }

    // Add unmatched USB video-only cameras (0 mics)
    for (const auto& kv : usb_videos) {
        if (std::find(matched_usb_keys.begin(), matched_usb_keys.end(), kv.usb_key) !=
            matched_usb_keys.end()) {
            continue;
        }
        PairedWebcam w;
        w.video_dev = kv.dev_node;
        w.card_id = fs::path(kv.dev_node).filename().string();
        w.usb_path = kv.usb_dir.filename().string();
        std::string vid = to_lower_copy(read_trimmed(kv.usb_dir / "idVendor"));
        std::string pid = to_lower_copy(read_trimmed(kv.usb_dir / "idProduct"));
        w.vid_pid = vid + ":" + pid;
        w.serial = read_trimmed(kv.usb_dir / "serial");
        std::string prod = read_trimmed(kv.usb_dir / "product");
        w.product = !prod.empty() ? prod : kv.v4l_name;
        w.hw_channels = 0;
        w.tier = 3;
        out.push_back(w);
    }

    std::sort(out.begin(), out.end(), [](const PairedWebcam& a, const PairedWebcam& b) {
        if (a.tier != b.tier) return a.tier < b.tier;
        if (a.usb_path != b.usb_path) return a.usb_path < b.usb_path;
        int ca = (a.card >= 0) ? a.card : 9999;
        int cb = (b.card >= 0) ? b.card : 9999;
        if (ca != cb) return ca < cb;
        return a.video_dev < b.video_dev;
    });
    for (size_t i = 0; i < out.size(); ++i) {
        out[i].name = "cam" + std::to_string(i + 1);
    }
    return out;
}

double now_monotonic_s() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

int run_cmd_quiet(const std::string& cmd) {
    return std::system((cmd + " >/dev/null 2>&1").c_str());
}

void lock_alsa_mic_volume(const PairedWebcam& cam, int vol_step, bool force_all) {
    if (cam.card < 0 || vol_step < 0) return;
    if (cam.vid_pid != "046d:085b" && !force_all) {
        std::cout << "  [" << cam.name << "] Leaving ALSA mixer at OS default for non-C925e ("
                  << (cam.vid_pid.empty() ? cam.product : cam.vid_pid)
                  << "; pass --mic-vol-all to force)\n";
        return;
    }
    std::ostringstream oss;
    oss << "amixer -c " << cam.card << " cset name='Mic Capture Volume' " << vol_step;
    run_cmd_quiet(oss.str());
}

void run_v4l2_ctrl(const std::string& vdev, const std::string& kv) {
    run_cmd_quiet("v4l2-ctl -d " + vdev + " -c " + kv);
}

void configure_camera_controls(const std::string& vdev, int exposure, int gain, bool manual_exposure) {
    if (vdev.empty()) return;
    if (manual_exposure) {
        // Two-step C925e lock verified on hardware, issued individually so missing controls
        // on other camera models do not abort auto_exposure=1 or exposure_time_absolute.
        run_v4l2_ctrl(vdev, "focus_automatic_continuous=0");
        run_v4l2_ctrl(vdev, "auto_exposure=1");
        run_v4l2_ctrl(vdev, "exposure_dynamic_framerate=0");
        run_v4l2_ctrl(vdev, "backlight_compensation=0");

        run_v4l2_ctrl(vdev, "focus_absolute=0");
        run_v4l2_ctrl(vdev, "zoom_absolute=100");
        run_v4l2_ctrl(vdev, "exposure_time_absolute=" + std::to_string(exposure));
        run_v4l2_ctrl(vdev, "gain=" + std::to_string(gain));
    } else {
        run_v4l2_ctrl(vdev, "focus_automatic_continuous=0");
        run_v4l2_ctrl(vdev, "exposure_dynamic_framerate=0");
        run_v4l2_ctrl(vdev, "auto_exposure=3");

        run_v4l2_ctrl(vdev, "focus_absolute=0");
        run_v4l2_ctrl(vdev, "zoom_absolute=100");
    }
}

void restore_camera_controls(const std::string& vdev) {
    if (vdev.empty()) return;
    run_v4l2_ctrl(vdev, "auto_exposure=3");
    run_v4l2_ctrl(vdev, "focus_automatic_continuous=1");
    run_v4l2_ctrl(vdev, "white_balance_automatic=1");
}

// ---------------- Multi-Channel PCM WAV Writer ----------------
class PcmWavWriter {
public:
    bool open(const std::filesystem::path& path, uint32_t fs, uint16_t num_ch) {
        f_.open(path, std::ios::binary);
        if (!f_) return false;
        fs_ = fs;
        num_ch_ = std::max<uint16_t>(1, num_ch);
        data_bytes_ = 0;
        write_header();
        return true;
    }

    void write_frames(const int16_t* interleaved, size_t n_frames) {
        if (!f_) return;
        size_t bytes = n_frames * static_cast<size_t>(num_ch_) * sizeof(int16_t);
        f_.write(reinterpret_cast<const char*>(interleaved), static_cast<std::streamsize>(bytes));
        data_bytes_ += static_cast<uint32_t>(bytes);
    }

    void close() {
        if (!f_) return;
        f_.seekp(0);
        write_header();
        f_.close();
    }

    ~PcmWavWriter() { close(); }

private:
    void write_header() {
        uint16_t audio_fmt = 1;
        uint16_t bits = 16;
        uint16_t block_align = static_cast<uint16_t>(num_ch_ * (bits / 8));
        uint32_t byte_rate = fs_ * block_align;
        uint32_t riff_size = 36 + data_bytes_;

        f_.write("RIFF", 4);
        f_.write(reinterpret_cast<const char*>(&riff_size), 4);
        f_.write("WAVEfmt ", 8);
        uint32_t fmt_size = 16;
        f_.write(reinterpret_cast<const char*>(&fmt_size), 4);
        f_.write(reinterpret_cast<const char*>(&audio_fmt), 2);
        f_.write(reinterpret_cast<const char*>(&num_ch_), 2);
        f_.write(reinterpret_cast<const char*>(&fs_), 4);
        f_.write(reinterpret_cast<const char*>(&byte_rate), 4);
        f_.write(reinterpret_cast<const char*>(&block_align), 2);
        f_.write(reinterpret_cast<const char*>(&bits), 2);
        f_.write("data", 4);
        f_.write(reinterpret_cast<const char*>(&data_bytes_), 4);
    }

    std::ofstream f_;
    uint32_t fs_ = kDefaultSampleRate;
    uint16_t num_ch_ = 2;
    uint32_t data_bytes_ = 0;
};

// ---------------- Audio Capture Stats & Worker ----------------
struct AudioStats {
    uint32_t channels = 0;
    uint32_t sample_rate_hz = 0;
    uint64_t total_frames = 0;
    uint64_t xruns = 0;
    std::vector<double> rms_dbfs;
    std::vector<double> peak_dbfs;
    double rms_max_dbfs = -120.0;
    double peak_max_dbfs = -120.0;
    double rms_l_dbfs = -120.0;
    double rms_r_dbfs = -120.0;
    double peak_l_dbfs = -120.0;
    double peak_r_dbfs = -120.0;
    uint64_t clipped_samples = 0;
    double est_t0_mono_s = 0.0;   // Extrapolated CLOCK_MONOTONIC timestamp of sample 0
    double meas_rate_hz = 0.0;
    double ppm_vs_monotonic = 0.0;
    bool ok = false;
};

bool probe_hw_audio_caps(const std::string& hw_dev,
                         unsigned int req_rate,
                         unsigned int& out_ch,
                         unsigned int& out_rate) {
    snd_pcm_t* pcm = nullptr;
    if (snd_pcm_open(&pcm, hw_dev.c_str(), SND_PCM_STREAM_CAPTURE, 0) < 0 || !pcm) {
        return false;
    }
    snd_pcm_hw_params_t* hw = nullptr;
    snd_pcm_hw_params_alloca(&hw);
    snd_pcm_hw_params_any(pcm, hw);

    unsigned int ch_min = 0, ch_max = 0;
    if (snd_pcm_hw_params_get_channels_min(hw, &ch_min) < 0 ||
        snd_pcm_hw_params_get_channels_max(hw, &ch_max) < 0 ||
        ch_max == 0) {
        snd_pcm_close(pcm);
        return false;
    }
    out_ch = (ch_max > 32) ? 2u : std::clamp(ch_max, 1u, 16u);
    snd_pcm_hw_params_set_channels(pcm, hw, out_ch);
    unsigned int r = req_rate;
    if (snd_pcm_hw_params_set_rate_near(pcm, hw, &r, nullptr) == 0 && r > 0) {
        out_rate = r;
    } else {
        out_rate = req_rate;
    }
    snd_pcm_close(pcm);
    return true;
}

snd_pcm_t* open_capture_with_hw_probe(const PairedWebcam& cam,
                                      unsigned int req_rate,
                                      unsigned int& out_ch,
                                      unsigned int& out_rate,
                                      snd_pcm_uframes_t& out_period) {
    unsigned int hw_ch = (cam.hw_channels >= 1)
        ? static_cast<unsigned int>(std::clamp(cam.hw_channels, 1, 16))
        : 2u;
    unsigned int hw_rate = req_rate;
    if (!probe_hw_audio_caps(cam.alsa_dev, req_rate, hw_ch, hw_rate)) {
        if (cam.hw_channels >= 1) {
            hw_ch = static_cast<unsigned int>(std::clamp(cam.hw_channels, 1, 16));
        }
    }

    auto try_open = [&](const std::string& dev_name, unsigned int ch, unsigned int target_rate,
                        snd_pcm_uframes_t& period_io, unsigned int& actual_rate, unsigned int& actual_ch) -> snd_pcm_t* {
        snd_pcm_t* pcm = nullptr;
        int err = snd_pcm_open(&pcm, dev_name.c_str(), SND_PCM_STREAM_CAPTURE, 0);
        if (err < 0 || !pcm) return nullptr;

        snd_pcm_hw_params_t* hw = nullptr;
        snd_pcm_hw_params_alloca(&hw);
        snd_pcm_hw_params_any(pcm, hw);
        snd_pcm_hw_params_set_access(pcm, hw, SND_PCM_ACCESS_RW_INTERLEAVED);
        if (snd_pcm_hw_params_set_format(pcm, hw, SND_PCM_FORMAT_S16_LE) < 0) {
            snd_pcm_close(pcm);
            return nullptr;
        }
        if (snd_pcm_hw_params_set_channels(pcm, hw, ch) < 0) {
            snd_pcm_close(pcm);
            return nullptr;
        }
        unsigned int r = target_rate;
        snd_pcm_hw_params_set_rate_near(pcm, hw, &r, nullptr);
        snd_pcm_uframes_t period = period_io;
        snd_pcm_hw_params_set_period_size_near(pcm, hw, &period, nullptr);
        snd_pcm_uframes_t buffer = period * kPeriods;
        snd_pcm_hw_params_set_buffer_size_near(pcm, hw, &buffer);

        if (snd_pcm_hw_params(pcm, hw) < 0) {
            snd_pcm_close(pcm);
            return nullptr;
        }
        actual_rate = r;
        actual_ch = ch;
        snd_pcm_hw_params_get_channels(hw, &actual_ch);
        snd_pcm_hw_params_get_rate(hw, &actual_rate, nullptr);
        period_io = period;
        return pcm;
    };

    snd_pcm_uframes_t period = kPeriodFrames;
    unsigned int actual_rate = hw_rate;
    unsigned int actual_ch = hw_ch;
    snd_pcm_t* pcm = try_open(cam.alsa_dev, hw_ch, hw_rate, period, actual_rate, actual_ch);

    if (!pcm && cam.alsa_dev.rfind("hw:", 0) == 0) {
        std::string plug_dev = "plug" + cam.alsa_dev;
        period = kPeriodFrames;
        pcm = try_open(plug_dev, hw_ch, hw_rate, period, actual_rate, actual_ch);
        if (pcm) {
            std::cerr << "[" << cam.name << "] Using " << plug_dev
                      << " (S16_LE fallback locked to ch=" << actual_ch
                      << ", rate=" << actual_rate << " Hz)\n";
        }
    }

    if (!pcm) return nullptr;
    out_ch = actual_ch;
    out_rate = actual_rate;
    out_period = period;
    return pcm;
}

void audio_worker(const PairedWebcam& cam,
                  const std::filesystem::path& out_dir,
                  unsigned int req_rate,
                  std::atomic<int>& ready_count,
                  const std::atomic<bool>& start_gate,
                  AudioStats& stats) {
    if (cam.alsa_dev.empty()) {
        ready_count.fetch_add(1);
        return;
    }

    unsigned int channels = 0;
    unsigned int rate = req_rate;
    snd_pcm_uframes_t period = kPeriodFrames;
    snd_pcm_t* pcm = open_capture_with_hw_probe(cam, req_rate, channels, rate, period);
    if (!pcm) {
        std::cerr << "[" << cam.name << "] ALSA capture open/hw_params failed (" << cam.alsa_dev << ")\n";
        ready_count.fetch_add(1);
        return;
    }
    stats.channels = channels;
    stats.sample_rate_hz = rate;

    // Enable CLOCK_MONOTONIC hardware timestamps
    snd_pcm_sw_params_t* sw = nullptr;
    snd_pcm_sw_params_alloca(&sw);
    snd_pcm_sw_params_current(pcm, sw);
    snd_pcm_sw_params_set_tstamp_mode(pcm, sw, SND_PCM_TSTAMP_ENABLE);
    snd_pcm_sw_params_set_tstamp_type(pcm, sw, SND_PCM_TSTAMP_TYPE_MONOTONIC);
    snd_pcm_sw_params(pcm, sw);

    snd_pcm_prepare(pcm);

    PcmWavWriter wav;
    if (!wav.open(out_dir / (cam.name + ".wav"), rate, static_cast<uint16_t>(channels))) {
        std::cerr << "[" << cam.name << "] Failed to open WAV output\n";
        snd_pcm_close(pcm);
        ready_count.fetch_add(1);
        return;
    }

    std::ofstream ts_csv(out_dir / (cam.name + "_audio_ts.csv"));
    ts_csv << "chunk_idx,hw_sample_idx,t_mono_s,frames_read_after\n";
    ts_csv << std::fixed << std::setprecision(9);

    ready_count.fetch_add(1);
    while (!start_gate.load(std::memory_order_acquire) && g_running.load()) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    snd_pcm_start(pcm);

    std::vector<int16_t> buf(period * channels);
    std::vector<double> reg_t;
    std::vector<double> reg_s;
    reg_t.reserve(8192);
    reg_s.reserve(8192);

    std::vector<double> sum_sq(channels, 0.0);
    std::vector<int32_t> peak(channels, 0);
    uint64_t clipped = 0;
    uint64_t total_read = 0;
    uint64_t chunk_idx = 0;

    while (g_running.load()) {
        snd_pcm_sframes_t got = snd_pcm_readi(pcm, buf.data(), period);
        if (got == -EPIPE) {
            stats.xruns++;
            snd_pcm_prepare(pcm);
            snd_pcm_start(pcm);
            continue;
        } else if (got < 0) {
            got = snd_pcm_recover(pcm, static_cast<int>(got), 1);
            if (got < 0) break;
            continue;
        }
        if (got == 0) continue;

        total_read += static_cast<uint64_t>(got);

        snd_pcm_uframes_t avail = 0;
        snd_htimestamp_t hts{};
        double t_mono = 0.0;
        uint64_t hw_sample_idx = total_read;
        if (snd_pcm_htimestamp(pcm, &avail, &hts) == 0 && (hts.tv_sec > 0 || hts.tv_nsec > 0)) {
            t_mono = static_cast<double>(hts.tv_sec) + static_cast<double>(hts.tv_nsec) * 1e-9;
            hw_sample_idx = total_read + static_cast<uint64_t>(avail);
        } else {
            t_mono = now_monotonic_s();
        }

        wav.write_frames(buf.data(), static_cast<size_t>(got));
        ts_csv << chunk_idx << "," << hw_sample_idx << "," << t_mono << "," << total_read << "\n";
        reg_t.push_back(t_mono);
        reg_s.push_back(static_cast<double>(hw_sample_idx));
        ++chunk_idx;

        for (snd_pcm_sframes_t i = 0; i < got; ++i) {
            for (unsigned int c = 0; c < channels; ++c) {
                int32_t s = buf[static_cast<size_t>(i) * channels + c];
                int32_t as = std::abs(s);
                if (as > peak[c]) peak[c] = as;
                if (as >= 32760) ++clipped;
                double fs = static_cast<double>(s) / 32768.0;
                sum_sq[c] += fs * fs;
            }
        }
    }

    wav.close();
    snd_pcm_close(pcm);

    stats.total_frames = total_read;
    stats.clipped_samples = clipped;
    if (total_read > 0 && channels > 0) {
        stats.rms_dbfs.resize(channels, -120.0);
        stats.peak_dbfs.resize(channels, -120.0);
        stats.rms_max_dbfs = -120.0;
        stats.peak_max_dbfs = -120.0;
        for (unsigned int c = 0; c < channels; ++c) {
            stats.rms_dbfs[c] = 10.0 * std::log10(sum_sq[c] / static_cast<double>(total_read) + 1e-15);
            stats.peak_dbfs[c] = 20.0 * std::log10(static_cast<double>(peak[c]) / 32768.0 + 1e-15);
            if (stats.rms_dbfs[c] > stats.rms_max_dbfs) stats.rms_max_dbfs = stats.rms_dbfs[c];
            if (stats.peak_dbfs[c] > stats.peak_max_dbfs) stats.peak_max_dbfs = stats.peak_dbfs[c];
        }
        stats.rms_l_dbfs = stats.rms_dbfs[0];
        stats.peak_l_dbfs = stats.peak_dbfs[0];
        stats.rms_r_dbfs = (channels >= 2) ? stats.rms_dbfs[1] : stats.rms_dbfs[0];
        stats.peak_r_dbfs = (channels >= 2) ? stats.peak_dbfs[1] : stats.peak_dbfs[0];
        stats.ok = true;
    }

    // Linear regression (hw_sample_idx = rate * (t - t_ref) + s0) skipping first/last 15 chunks
    if (reg_t.size() > 40) {
        size_t i0 = 15;
        size_t i1 = reg_t.size() - 15;
        size_t n = i1 - i0;
        double t_ref = reg_t[i0];
        double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        for (size_t i = i0; i < i1; ++i) {
            double x = reg_t[i] - t_ref;
            double y = reg_s[i];
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
        }
        double denom = static_cast<double>(n) * sxx - sx * sx;
        if (std::abs(denom) > 1e-12) {
            double slope = (static_cast<double>(n) * sxy - sx * sy) / denom;
            double intercept = (sy - slope * sx) / static_cast<double>(n);
            stats.meas_rate_hz = slope;
            stats.ppm_vs_monotonic = (slope - static_cast<double>(rate)) / static_cast<double>(rate) * 1e6;
            // Sample 0 occurred when y = 0 => x = -intercept / slope => t0 = t_ref - intercept / slope
            stats.est_t0_mono_s = t_ref - intercept / slope;
        }
    } else if (!reg_t.empty()) {
        stats.meas_rate_hz = static_cast<double>(rate);
        stats.est_t0_mono_s = reg_t[0] - reg_s[0] / static_cast<double>(rate);
    }
}

// ---------------- Video Capture Stats & V4L2 MMAP Worker ----------------
struct VideoStats {
    uint64_t frames_saved = 0;
    uint64_t error_frames = 0;
    uint64_t total_bytes = 0;
    int width = 0;
    int height = 0;
    std::string actual_format;
    double meas_fps = 0.0;
    double first_ts_mono_s = 0.0;
    double max_luma_mean = 0.0;
    uint8_t max_pixel_y = 0;
    bool ok = false;
};

int xioctl(int fd, unsigned long request, void* arg) {
    int r;
    do {
        r = ioctl(fd, request, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

void video_worker(const PairedWebcam& cam,
                  const std::filesystem::path& out_dir,
                  int req_w, int req_h, int req_fps,
                  bool req_mjpg,
                  std::atomic<int>& ready_count,
                  const std::atomic<bool>& start_gate,
                  VideoStats& stats) {
    if (!cam.record_video || cam.video_dev.empty()) {
        ready_count.fetch_add(1);
        return;
    }

    int fd = ::open(cam.video_dev.c_str(), O_RDWR | O_NONBLOCK, 0);
    if (fd < 0) {
        std::cerr << "[" << cam.name << "] V4L2 open failed (" << cam.video_dev << "): "
                  << std::strerror(errno) << "\n";
        ready_count.fetch_add(1);
        return;
    }

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = static_cast<uint32_t>(req_w);
    fmt.fmt.pix.height = static_cast<uint32_t>(req_h);
    fmt.fmt.pix.pixelformat = req_mjpg ? V4L2_PIX_FMT_MJPEG : V4L2_PIX_FMT_YUYV;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(fd, VIDIOC_S_FMT, &fmt) < 0) {
        if (req_mjpg) {
            std::memset(&fmt, 0, sizeof(fmt));
            fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            fmt.fmt.pix.width = static_cast<uint32_t>(req_w);
            fmt.fmt.pix.height = static_cast<uint32_t>(req_h);
            fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
            fmt.fmt.pix.field = V4L2_FIELD_NONE;
            if (xioctl(fd, VIDIOC_S_FMT, &fmt) < 0) {
                std::cerr << "[" << cam.name << "] VIDIOC_S_FMT failed for both MJPG and YUYV\n";
                ::close(fd);
                ready_count.fetch_add(1);
                return;
            }
            std::cerr << "[" << cam.name << "] MJPG unsupported; fell back to YUYV\n";
        } else {
            std::cerr << "[" << cam.name << "] VIDIOC_S_FMT failed\n";
            ::close(fd);
            ready_count.fetch_add(1);
            return;
        }
    }
    stats.width = static_cast<int>(fmt.fmt.pix.width);
    stats.height = static_cast<int>(fmt.fmt.pix.height);
    bool is_mjpg = (fmt.fmt.pix.pixelformat == V4L2_PIX_FMT_MJPEG);
    stats.actual_format = is_mjpg ? "MJPG" : "YUYV";
    size_t expected_yuyv_bytes = static_cast<size_t>(stats.width) * static_cast<size_t>(stats.height) * 2;

    v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    parm.parm.capture.timeperframe.numerator = 1;
    parm.parm.capture.timeperframe.denominator = static_cast<uint32_t>(req_fps);
    xioctl(fd, VIDIOC_S_PARM, &parm);

    v4l2_requestbuffers req{};
    req.count = 4;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
        std::cerr << "[" << cam.name << "] VIDIOC_REQBUFS failed\n";
        ::close(fd);
        ready_count.fetch_add(1);
        return;
    }

    struct MmapBuf { void* ptr = MAP_FAILED; size_t len = 0; };
    std::vector<MmapBuf> bufs(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
        v4l2_buffer b{};
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        b.memory = V4L2_MEMORY_MMAP;
        b.index = i;
        if (xioctl(fd, VIDIOC_QUERYBUF, &b) < 0) {
            ::close(fd);
            ready_count.fetch_add(1);
            return;
        }
        bufs[i].len = b.length;
        bufs[i].ptr = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, b.m.offset);
        xioctl(fd, VIDIOC_QBUF, &b);
    }

    std::string ext = is_mjpg ? "_video.mjpg" : "_video.yuyv";
    std::ofstream raw_out(out_dir / (cam.name + ext), std::ios::binary);
    std::ofstream ts_csv(out_dir / (cam.name + "_video_ts.csv"));
    if (is_mjpg) {
        ts_csv << "frame_idx,t_mono_s,v4l2_seq,err_flag,byte_offset,byte_size\n";
    } else {
        ts_csv << "frame_idx,t_mono_s,v4l2_seq,err_flag,mean_y,max_y\n";
    }
    ts_csv << std::fixed << std::setprecision(9);

    ready_count.fetch_add(1);
    while (!start_gate.load(std::memory_order_acquire) && g_running.load()) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    xioctl(fd, VIDIOC_STREAMON, &type);

    double first_ts = 0.0, last_ts = 0.0;
    double sum_mean_y = 0.0;
    uint8_t global_max_y = 0;
    uint64_t byte_offset = 0;

    while (g_running.load()) {
        pollfd pfd{fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, 100);
        if (pr <= 0) continue;

        v4l2_buffer b{};
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        b.memory = V4L2_MEMORY_MMAP;
        if (xioctl(fd, VIDIOC_DQBUF, &b) < 0) continue;

        const uint8_t* p = static_cast<const uint8_t*>(bufs[b.index].ptr);
        bool is_err = (b.flags & V4L2_BUF_FLAG_ERROR) != 0;
        if (is_mjpg) {
            if (b.bytesused < 128 || p[0] != 0xFF || p[1] != 0xD8) {
                is_err = true;
            }
        } else {
            if (b.bytesused < expected_yuyv_bytes) {
                is_err = true;
            }
        }

        double ts = static_cast<double>(b.timestamp.tv_sec) +
                    static_cast<double>(b.timestamp.tv_usec) * 1e-6;
        if (ts <= 0.0) ts = now_monotonic_s();

        if (is_err) {
            stats.error_frames++;
        } else if (is_mjpg) {
            size_t nbytes = static_cast<size_t>(b.bytesused);
            raw_out.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(nbytes));
            ts_csv << stats.frames_saved << "," << ts << "," << b.sequence << ",0,"
                   << byte_offset << "," << nbytes << "\n";
            byte_offset += nbytes;
            stats.total_bytes += nbytes;
            if (stats.frames_saved == 0) first_ts = ts;
            last_ts = ts;
            stats.frames_saved++;
        } else {
            raw_out.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(expected_yuyv_bytes));
            stats.total_bytes += expected_yuyv_bytes;

            uint64_t sum_y = 0;
            uint8_t frame_max_y = 0;
            size_t npix = static_cast<size_t>(stats.width) * static_cast<size_t>(stats.height);
            for (size_t k = 0; k < npix; ++k) {
                uint8_t y = p[2 * k];
                sum_y += y;
                if (y > frame_max_y) frame_max_y = y;
            }
            double mean_y = static_cast<double>(sum_y) / static_cast<double>(npix);
            sum_mean_y += mean_y;
            if (frame_max_y > global_max_y) global_max_y = frame_max_y;

            ts_csv << stats.frames_saved << "," << ts << "," << b.sequence << ",0,"
                   << std::setprecision(2) << mean_y << std::setprecision(9) << ","
                   << static_cast<int>(frame_max_y) << "\n";
            if (stats.frames_saved == 0) first_ts = ts;
            last_ts = ts;
            stats.frames_saved++;
        }

        xioctl(fd, VIDIOC_QBUF, &b);
    }

    xioctl(fd, VIDIOC_STREAMOFF, &type);
    for (auto& mb : bufs) {
        if (mb.ptr != MAP_FAILED) munmap(mb.ptr, mb.len);
    }
    ::close(fd);

    stats.first_ts_mono_s = first_ts;
    stats.max_pixel_y = global_max_y;
    if (stats.frames_saved > 0) {
        if (!is_mjpg) {
            stats.max_luma_mean = sum_mean_y / static_cast<double>(stats.frames_saved);
        }
        stats.ok = true;
    }
    if (stats.frames_saved > 1 && last_ts > first_ts) {
        stats.meas_fps = static_cast<double>(stats.frames_saved - 1) / (last_ts - first_ts);
    }
}

struct CuePhase {
    int start_s;
    int end_s;
    std::string id;
    std::string split;
    std::string title;
    std::string detail;
};

std::vector<CuePhase> build_demo4m_cues() {
    return {
        {0,   8,   "quiet_bg",           "sync",  "QUIET ROOM (8 s)",
         "Everyone stay still and silent (background noise floor + static camera frame)."},
        {8,   15,  "start_claps",        "sync",  "START SYNC CLAPS (7 s)",
         "Stand in center, give 2 SHARP CLAPS visible to BOTH cameras (syncs phone memos)."},
        {15,  75,  "cal_walk",           "train", "CALIBRATION WALK (60 s)",
         "ONE person walks slow figure-8 (left/right, near wall & closer) talking NONSTOP with bright light."},
        {75,  100, "solo_a",             "train", "SPEAKER A SOLO (25 s)",
         "Speaker A talks NONSTOP with bright light (12 s left, 13 s right). Speaker B stays silent."},
        {100, 125, "solo_b",             "train", "SPEAKER B SOLO (25 s)",
         "Speaker B talks NONSTOP with bright light (12 s left, 13 s right). Speaker A stays silent."},
        {125, 165, "overlap_stationary", "test",  "BLIND OVERLAP: STATIONARY (40 s)",
         "Both stand 1.5-2 m apart talking NONSTOP at equal volume. Switch light every 10 s."},
        {165, 195, "overlap_close",      "test",  "BLIND OVERLAP: CLOSE TOGETHER (30 s)",
         "Both stand 0.7-1 m apart talking NONSTOP at equal volume. Switch light every 10 s."},
        {195, 235, "overlap_moving",     "test",  "BLIND OVERLAP: MOVING & CROSSING (40 s)",
         "Both wander and cross paths talking NONSTOP at equal volume. Switch light every 10-15 s."},
        {235, 245, "end_claps",          "sync",  "END SYNC CLAPS (10 s)",
         "Stand in center, give 2 SHARP CLAPS visible to BOTH cameras, then quiet."}
    };
}

std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    int duration_s = 30;
    int countdown_s = 3;
    int mic_vol = 9;        // 0..15 (+20..+50 dB in 2 dB steps); 9 = +38 dB (4 dB extra headroom vs default 11)
    bool mic_vol_all = false;
    unsigned int req_rate = kDefaultSampleRate;
    int width = 160;
    int height = 90;
    int fps = 5;
    bool use_mjpg = false;
    bool use_cues = false;
    bool preflight = false;
    int exposure = 80;      // Manual low exposure so flashlight stands out clearly without saturating room
    int cam_gain = 32;
    bool manual_exp = true;
    bool list_only = false;
    int max_cams = 0;       // 0 = all detected
    int max_video = -1;     // -1 = all video-capable cameras; 0 = audio-only; N = first N video cams
    std::string cams_filter = "all";
    std::string label = "flashlight_walk";
    std::string note;
    std::string custom_out_dir;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--preset") {
            std::string p = to_lower_copy(next_val());
            if (p == "demo4m") {
                use_mjpg = true;
                width = 640;
                height = 360;
                fps = 10;
                duration_s = 245;
                use_cues = true;
                label = "demo4m";
            } else {
                std::cerr << "Unknown preset: " << p << " (supported: demo4m)\n";
                return 1;
            }
        } else if (a == "--preflight") {
            preflight = true;
            use_mjpg = true;
            width = 640;
            height = 360;
            fps = 10;
            duration_s = 3;
            countdown_s = 1;
            use_cues = false;
            custom_out_dir = "recordings/preflight_latest";
            label = "preflight";
        } else if (a == "--format") {
            std::string f = to_lower_copy(next_val());
            if (f == "mjpg" || f == "mjpeg") {
                use_mjpg = true;
            } else if (f == "yuyv") {
                use_mjpg = false;
            } else {
                std::cerr << "Unknown format: " << f << " (supported: mjpg, yuyv)\n";
                return 1;
            }
        } else if (a == "--cues") use_cues = true;
        else if (a == "--no-cues") use_cues = false;
        else if (a == "--duration") duration_s = std::stoi(next_val());
        else if (a == "--countdown") countdown_s = std::stoi(next_val());
        else if (a == "--mic-vol") mic_vol = std::stoi(next_val());
        else if (a == "--mic-vol-all") mic_vol_all = true;
        else if (a == "--rate") req_rate = static_cast<unsigned int>(std::max(8000, std::stoi(next_val())));
        else if (a == "--fps") fps = std::stoi(next_val());
        else if (a == "--width") width = std::stoi(next_val());
        else if (a == "--height") height = std::stoi(next_val());
        else if (a == "--exposure") exposure = std::stoi(next_val());
        else if (a == "--cam-gain") cam_gain = std::stoi(next_val());
        else if (a == "--auto-exposure") manual_exp = false;
        else if (a == "--max-cams") max_cams = std::max(0, std::stoi(next_val()));
        else if (a == "--max-video") max_video = std::stoi(next_val());
        else if (a == "--cams") cams_filter = next_val();
        else if (a == "--label") label = next_val();
        else if (a == "--note") note = next_val();
        else if (a == "--out-dir") custom_out_dir = next_val();
        else if (a == "--list-devices") list_only = true;
        else if (a == "--help" || a == "-h") {
            std::cout << "Usage: record_session [options]\n"
                      << "  --preset demo4m      Guided 4-min take: 640x360 MJPG @ 10 fps, 245 s, silent cues\n"
                      << "  --preflight          Quick 3 s test into recordings/preflight_latest (640x360 MJPG @ 10 fps)\n"
                      << "  --format mjpg|yuyv   Video pixel format (default: yuyv; demo4m/preflight use mjpg)\n"
                      << "  --cues / --no-cues   Print silent 4-min stage cues and save timeline in meta.json\n"
                      << "  --duration 30        Recording length in seconds (default: 30; demo4m: 245)\n"
                      << "  --countdown 3        Countdown before capture starts (default: 3)\n"
                      << "  --cams LIST          Comma-separated cameras to record (e.g. cam1,cam2,cam3 or 1,3; default: all)\n"
                      << "  --max-cams N         Max cameras to record (0 = all detected; default: 0)\n"
                      << "  --max-video N        Max cameras with video (-1 = all, 0 = audio-only, 2 = first 2; default: -1)\n"
                      << "  --rate 32000         Preferred audio sample rate in Hz (default: 32000)\n"
                      << "  --label name         Folder suffix under recordings/ (default: flashlight_walk)\n"
                      << "  --out-dir path       Explicit output folder (overrides recordings/<stamp>_<label>)\n"
                      << "  --note 'text'        Scene note saved in meta.json\n"
                      << "  --mic-vol 9          C925e ALSA Mic Capture Volume 0..15 (+20..+50 dB, default: 9 = +38 dB)\n"
                      << "  --mic-vol-all        Also force --mic-vol onto non-C925e cameras\n"
                      << "  --width 160 --height 90 --fps 5   Video resolution and FPS\n"
                      << "  --exposure 80        Manual V4L2 exposure_time_absolute (default: 80)\n"
                      << "  --cam-gain 32        Manual V4L2 gain 0..255 (default: 32)\n"
                      << "  --auto-exposure      Leave V4L2 auto_exposure on instead of manual lock\n"
                      << "  --list-devices       Print detected audio/video cameras and exit\n";
            return 0;
        }
    }

    auto all_cams = detect_paired_webcams();
    if (list_only) {
        std::cout << "Detected cameras / capture devices (" << all_cams.size() << "):\n";
        for (const auto& c : all_cams) {
            std::cout << "  " << c.name
                      << ": audio=" << (c.alsa_dev.empty() ? "none" : c.alsa_dev)
                      << " ch=" << (c.hw_channels >= 0 ? std::to_string(c.hw_channels) : "?")
                      << " rates=[" << (c.hw_rates.empty() ? "n/a" : c.hw_rates) << "]"
                      << " video=" << (c.video_dev.empty() ? "none" : c.video_dev)
                      << " usb=" << (c.usb_path.empty() ? "n/a" : c.usb_path)
                      << " vid:pid=" << (c.vid_pid.empty() ? "n/a" : c.vid_pid)
                      << " serial=" << (c.serial.empty() ? "n/a" : c.serial)
                      << " product='" << c.product << "'\n";
        }
        return 0;
    }

    std::vector<PairedWebcam> cams;
    std::string filter_low = to_lower_copy(trim_copy(cams_filter));
    if (filter_low.empty() || filter_low == "all") {
        cams = all_cams;
    } else {
        std::istringstream fss(cams_filter);
        std::string tok;
        std::vector<std::string> picked_names;
        while (std::getline(fss, tok, ',')) {
            tok = trim_copy(tok);
            if (tok.empty()) continue;
            bool is_num = std::all_of(tok.begin(), tok.end(), [](unsigned char ch) { return std::isdigit(ch) != 0; });
            const PairedWebcam* match = nullptr;
            if (is_num) {
                int idx = std::stoi(tok);
                if (idx >= 1 && idx <= static_cast<int>(all_cams.size())) {
                    match = &all_cams[static_cast<size_t>(idx - 1)];
                }
            } else {
                std::string tok_low = to_lower_copy(tok);
                for (const auto& c : all_cams) {
                    if (to_lower_copy(c.name) == tok_low) {
                        match = &c;
                        break;
                    }
                }
            }
            if (!match) {
                std::cerr << "Unknown camera selector in --cams: '" << tok << "'\n";
                return 1;
            }
            if (std::find(picked_names.begin(), picked_names.end(), match->name) == picked_names.end()) {
                picked_names.push_back(match->name);
                cams.push_back(*match);
            }
        }
    }

    if (max_cams > 0 && cams.size() > static_cast<size_t>(max_cams)) {
        cams.resize(static_cast<size_t>(max_cams));
    }

    if (cams.empty()) {
        std::cerr << "No cameras or capture devices found.\n";
        return 1;
    }

    int video_enabled_count = 0;
    int audio_worker_count = 0;
    for (auto& c : cams) {
        if (!c.alsa_dev.empty()) ++audio_worker_count;
        if (!c.video_dev.empty() && (max_video < 0 || video_enabled_count < max_video)) {
            c.record_video = true;
            ++video_enabled_count;
        } else {
            c.record_video = false;
        }
    }

    int expected_ready = audio_worker_count + video_enabled_count;
    if (expected_ready == 0) {
        std::cerr << "No active audio or video streams to record (check --max-video / device list).\n";
        return 1;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    // Sanitize label and create output folder
    std::string safe_label;
    for (char c : label) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') safe_label.push_back(c);
        else safe_label.push_back('_');
    }
    if (safe_label.empty()) safe_label = "session";

    std::filesystem::path out_dir;
    if (!custom_out_dir.empty()) {
        out_dir = custom_out_dir;
        if (preflight) {
            std::error_code ec;
            std::filesystem::remove_all(out_dir, ec);
        }
    } else {
        std::time_t t_now = std::time(nullptr);
        std::tm tm_now{};
        localtime_r(&t_now, &tm_now);
        char stamp[32];
        std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &tm_now);
        out_dir = std::filesystem::path("recordings") / (std::string(stamp) + "_" + safe_label);
    }
    std::filesystem::create_directories(out_dir);

    std::cout << "Output folder: " << out_dir.string() << " (" << cams.size() << " camera(s), "
              << audio_worker_count << " audio, " << video_enabled_count << " video)\n";
    for (const auto& c : cams) {
        std::string vid_desc = c.video_dev.empty()
            ? "none"
            : (c.record_video ? c.video_dev : (c.video_dev + " [skipped via --max-video]"));
        std::cout << "  " << c.name << ": audio=" << (c.alsa_dev.empty() ? "none" : c.alsa_dev)
                  << " (ch=" << (c.hw_channels >= 0 ? std::to_string(c.hw_channels) : "?") << ")"
                  << " video=" << vid_desc
                  << " (usb=" << (c.usb_path.empty() ? "n/a" : c.usb_path)
                  << ", serial=" << (c.serial.empty() ? "n/a" : c.serial) << ")\n";
        if (!c.alsa_dev.empty()) {
            lock_alsa_mic_volume(c, mic_vol, mic_vol_all);
        }
        if (c.record_video && !c.video_dev.empty()) {
            configure_camera_controls(c.video_dev, exposure, cam_gain, manual_exp);
        }
    }
    std::cout << "ALSA target rate=" << req_rate << " Hz, C925e Mic Capture Volume=" << mic_vol
              << " (+" << (20 + 2 * mic_vol) << " dB) | Video="
              << width << "x" << height << " " << (use_mjpg ? "MJPG" : "YUYV") << " @ " << fps << " fps"
              << (manual_exp ? (" (manual exp=" + std::to_string(exposure) + ", gain=" + std::to_string(cam_gain) + ")")
                             : " (auto exposure)")
              << "\n";

    if (use_cues) {
        std::cout << "REMINDER: Start BOTH phone voice memo recordings BEFORE the countdown ends.\n";
    }

    if (countdown_s > 0) {
        for (int s = countdown_s; s > 0 && g_running.load(); --s) {
            std::cout << "Starting in " << s << "...\n" << std::flush;
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    }

    std::atomic<int> ready_count{0};
    std::atomic<bool> start_gate{false};
    std::vector<AudioStats> a_stats(cams.size());
    std::vector<VideoStats> v_stats(cams.size());
    std::vector<std::thread> audio_threads;
    std::vector<std::thread> video_threads;
    audio_threads.reserve(cams.size());
    video_threads.reserve(cams.size());

    for (size_t i = 0; i < cams.size(); ++i) {
        if (!cams[i].alsa_dev.empty()) {
            audio_threads.emplace_back(audio_worker, std::cref(cams[i]), std::cref(out_dir), req_rate,
                                       std::ref(ready_count), std::cref(start_gate), std::ref(a_stats[i]));
        }
        if (cams[i].record_video && !cams[i].video_dev.empty()) {
            video_threads.emplace_back(video_worker, std::cref(cams[i]), std::cref(out_dir),
                                       width, height, fps, use_mjpg,
                                       std::ref(ready_count), std::cref(start_gate), std::ref(v_stats[i]));
        }
    }

    while (ready_count.load() < expected_ready && g_running.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    double t_gate = now_monotonic_s();
    start_gate.store(true, std::memory_order_release);
    if (preflight) {
        std::cout << "\n>>> PREFLIGHT CAPTURE (" << duration_s << " s) — HOLD LIGHT & TALK NORMALLY <<<\n" << std::flush;
    } else if (use_cues) {
        std::cout << "\n>>> GUIDED RECORDING STARTED (" << duration_s << " s) — FOLLOW SILENT CUES BELOW <<<\n" << std::flush;
    } else {
        std::cout << "\n>>> RECORDING NOW (" << duration_s << " s) — WALK & TALK WITH FLASHLIGHT <<<\n" << std::flush;
    }

    std::vector<CuePhase> cues = use_cues ? build_demo4m_cues() : std::vector<CuePhase>{};
    int cur_cue_idx = -1;
    int warned_cue_idx = -1;

    auto t_start = std::chrono::steady_clock::now();
    auto t_end = t_start + std::chrono::seconds(duration_s);
    int last_printed_sec = -1;
    while (g_running.load() && std::chrono::steady_clock::now() < t_end) {
        auto now = std::chrono::steady_clock::now();
        int elapsed = static_cast<int>(std::chrono::duration_cast<std::chrono::seconds>(now - t_start).count());
        int rem = static_cast<int>(std::chrono::duration_cast<std::chrono::seconds>(t_end - now).count());

        if (use_cues) {
            for (size_t ci = 0; ci < cues.size(); ++ci) {
                if (elapsed >= cues[ci].start_s && elapsed < cues[ci].end_s) {
                    if (static_cast<int>(ci) != cur_cue_idx) {
                        cur_cue_idx = static_cast<int>(ci);
                        std::cout << "\n================================================================\n"
                                  << "  [" << elapsed << " s / " << duration_s << " s]  " << cues[ci].title << "\n"
                                  << "  >> " << cues[ci].detail << "\n"
                                  << "================================================================\n"
                                  << std::flush;
                    }
                    if (ci + 1 < cues.size() &&
                        cues[ci + 1].start_s - elapsed <= 3 &&
                        static_cast<int>(ci + 1) != warned_cue_idx) {
                        warned_cue_idx = static_cast<int>(ci + 1);
                        std::cout << "  ... next in 3 s: " << cues[ci + 1].title << "\n" << std::flush;
                    }
                    break;
                }
            }
            if (elapsed != last_printed_sec && elapsed > 0 && elapsed % 10 == 0) {
                std::cout << "  [t=" << elapsed << " s | " << rem << " s left]\n" << std::flush;
                last_printed_sec = elapsed;
            }
        } else {
            if (rem != last_printed_sec && (rem % 5 == 0 || rem <= 3) && rem > 0) {
                std::cout << "  " << rem << " s remaining...\n" << std::flush;
                last_printed_sec = rem;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    g_running.store(false);

    for (auto& t : audio_threads) {
        if (t.joinable()) t.join();
    }
    for (auto& t : video_threads) {
        if (t.joinable()) t.join();
    }

    for (const auto& c : cams) {
        if (c.record_video && !c.video_dev.empty()) {
            restore_camera_controls(c.video_dev);
        }
    }

    std::vector<size_t> audio_ok_indices;
    for (size_t i = 0; i < cams.size(); ++i) {
        if (a_stats[i].ok) audio_ok_indices.push_back(i);
    }

    double sto_ms = 0.0;
    double rel_sro_ppm = 0.0;
    bool has_pair_sync = (audio_ok_indices.size() >= 2);
    if (has_pair_sync) {
        size_t i0 = audio_ok_indices[0];
        size_t i1 = audio_ok_indices[1];
        sto_ms = (a_stats[i0].est_t0_mono_s - a_stats[i1].est_t0_mono_s) * 1000.0;
        rel_sro_ppm = a_stats[i0].ppm_vs_monotonic - a_stats[i1].ppm_vs_monotonic;
    }

    std::string actual_fmt = use_mjpg ? "MJPG" : "YUYV";
    int actual_w = width;
    int actual_h = height;
    for (size_t i = 0; i < cams.size(); ++i) {
        if (v_stats[i].ok || !v_stats[i].actual_format.empty()) {
            if (!v_stats[i].actual_format.empty()) actual_fmt = v_stats[i].actual_format;
            if (v_stats[i].width > 0) actual_w = v_stats[i].width;
            if (v_stats[i].height > 0) actual_h = v_stats[i].height;
            break;
        }
    }

    // Write meta.json
    std::ofstream meta(out_dir / "meta.json");
    meta << std::fixed << std::setprecision(6);
    meta << "{\n"
         << "  \"label\": \"" << json_escape(safe_label) << "\",\n"
         << "  \"note\": \"" << json_escape(note) << "\",\n"
         << "  \"duration_requested_s\": " << duration_s << ",\n"
         << "  \"camera_count\": " << cams.size() << ",\n"
         << "  \"camera_order\": [";
    for (size_t i = 0; i < cams.size(); ++i) {
        meta << "\"" << json_escape(cams[i].name) << "\"" << (i + 1 < cams.size() ? ", " : "");
    }
    meta << "],\n"
         << "  \"sample_rate_hz\": " << req_rate << ",\n"
         << "  \"mic_capture_volume_step\": " << mic_vol << ",\n"
         << "  \"mic_capture_gain_db\": " << (20 + 2 * mic_vol) << ",\n"
         << "  \"video_format\": \"" << json_escape(actual_fmt) << "\",\n"
         << "  \"video_width\": " << actual_w << ",\n"
         << "  \"video_height\": " << actual_h << ",\n"
         << "  \"video_fps_requested\": " << fps << ",\n"
         << "  \"max_video\": " << max_video << ",\n"
         << "  \"manual_exposure\": " << (manual_exp ? "true" : "false") << ",\n"
         << "  \"exposure_time_absolute\": " << exposure << ",\n"
         << "  \"camera_gain\": " << cam_gain << ",\n"
         << "  \"gate_t_mono_s\": " << std::setprecision(9) << t_gate << std::setprecision(6) << ",\n";
    if (has_pair_sync) {
        meta << "  \"audio_sto_ms_cam1_minus_cam2\": " << sto_ms << ",\n"
             << "  \"audio_rel_sro_ppm_cam1_minus_cam2\": " << rel_sro_ppm << ",\n";
    }

    if (!cues.empty()) {
        meta << "  \"cues\": [\n";
        for (size_t ci = 0; ci < cues.size(); ++ci) {
            const auto& c = cues[ci];
            meta << "    {\"id\": \"" << json_escape(c.id)
                 << "\", \"split\": \"" << json_escape(c.split)
                 << "\", \"start_s\": " << c.start_s
                 << ", \"end_s\": " << c.end_s
                 << ", \"title\": \"" << json_escape(c.title) << "\"}"
                 << (ci + 1 < cues.size() ? "," : "") << "\n";
        }
        meta << "  ],\n";
    }

    meta << "  \"cameras\": {\n";
    for (size_t i = 0; i < cams.size(); ++i) {
        const auto& c = cams[i];
        const auto& a = a_stats[i];
        const auto& v = v_stats[i];
        double fs_eff = (a.sample_rate_hz > 0) ? static_cast<double>(a.sample_rate_hz)
                                               : static_cast<double>(req_rate);
        double avg_kb = (v.frames_saved > 0)
            ? (static_cast<double>(v.total_bytes) / static_cast<double>(v.frames_saved) / 1024.0)
            : 0.0;
        double sto_vs_ref = 0.0;
        double sro_vs_ref = 0.0;
        if (!audio_ok_indices.empty() && a.ok) {
            size_t iref = audio_ok_indices[0];
            sto_vs_ref = (a.est_t0_mono_s - a_stats[iref].est_t0_mono_s) * 1000.0;
            sro_vs_ref = a.ppm_vs_monotonic - a_stats[iref].ppm_vs_monotonic;
        }

        meta << "    \"" << json_escape(c.name) << "\": {\n"
             << "      \"alsa_dev\": \"" << json_escape(c.alsa_dev) << "\",\n"
             << "      \"video_dev\": \"" << json_escape(c.video_dev) << "\",\n"
             << "      \"usb_path\": \"" << json_escape(c.usb_path) << "\",\n"
             << "      \"vid_pid\": \"" << json_escape(c.vid_pid) << "\",\n"
             << "      \"serial\": \"" << json_escape(c.serial) << "\",\n"
             << "      \"product\": \"" << json_escape(c.product) << "\",\n"
             << "      \"has_audio\": " << (a.ok ? "true" : "false") << ",\n"
             << "      \"has_video\": " << (v.ok ? "true" : "false") << ",\n"
             << "      \"audio_channels\": " << a.channels << ",\n"
             << "      \"audio_sample_rate_hz\": " << a.sample_rate_hz << ",\n"
             << "      \"audio_frames\": " << a.total_frames << ",\n"
             << "      \"audio_duration_s\": " << (static_cast<double>(a.total_frames) / fs_eff) << ",\n"
             << "      \"audio_xruns\": " << a.xruns << ",\n"
             << "      \"rms_ch_dbfs\": [";
        for (size_t ch = 0; ch < a.rms_dbfs.size(); ++ch) {
            meta << a.rms_dbfs[ch] << (ch + 1 < a.rms_dbfs.size() ? ", " : "");
        }
        meta << "],\n"
             << "      \"peak_ch_dbfs\": [";
        for (size_t ch = 0; ch < a.peak_dbfs.size(); ++ch) {
            meta << a.peak_dbfs[ch] << (ch + 1 < a.peak_dbfs.size() ? ", " : "");
        }
        meta << "],\n"
             << "      \"rms_fl_dbfs\": " << a.rms_l_dbfs << ",\n"
             << "      \"rms_fr_dbfs\": " << a.rms_r_dbfs << ",\n"
             << "      \"peak_fl_dbfs\": " << a.peak_l_dbfs << ",\n"
             << "      \"peak_fr_dbfs\": " << a.peak_r_dbfs << ",\n"
             << "      \"clipped_samples\": " << a.clipped_samples << ",\n"
             << "      \"est_t0_mono_s\": " << std::setprecision(9) << a.est_t0_mono_s << std::setprecision(6) << ",\n"
             << "      \"meas_rate_hz\": " << a.meas_rate_hz << ",\n"
             << "      \"ppm_vs_monotonic\": " << a.ppm_vs_monotonic << ",\n"
             << "      \"sto_ms_vs_ref\": " << sto_vs_ref << ",\n"
             << "      \"rel_sro_ppm_vs_ref\": " << sro_vs_ref << ",\n"
             << "      \"video_format\": \"" << json_escape(v.actual_format) << "\",\n"
             << "      \"video_width\": " << v.width << ",\n"
             << "      \"video_height\": " << v.height << ",\n"
             << "      \"video_frames\": " << v.frames_saved << ",\n"
             << "      \"video_error_frames\": " << v.error_frames << ",\n"
             << "      \"video_meas_fps\": " << v.meas_fps << ",\n"
             << "      \"video_avg_kb\": " << avg_kb << ",\n"
             << "      \"video_avg_mean_y\": " << v.max_luma_mean << ",\n"
             << "      \"video_peak_y\": " << static_cast<int>(v.max_pixel_y) << "\n"
             << "    }" << (i + 1 < cams.size() ? "," : "") << "\n";
    }
    meta << "  }\n}\n";
    meta.close();

    std::cout << "\n>>> RECORDING COMPLETE: " << out_dir.string() << " <<<\n";
    for (size_t i = 0; i < cams.size(); ++i) {
        const auto& a = a_stats[i];
        const auto& v = v_stats[i];
        double fs_eff = (a.sample_rate_hz > 0) ? static_cast<double>(a.sample_rate_hz)
                                               : static_cast<double>(req_rate);
        double avg_kb = (v.frames_saved > 0)
            ? (static_cast<double>(v.total_bytes) / static_cast<double>(v.frames_saved) / 1024.0)
            : 0.0;
        std::cout << std::fixed << std::setprecision(1) << "  [" << cams[i].name << "] ";
        if (a.ok) {
            std::cout << "audio=" << (static_cast<double>(a.total_frames) / fs_eff)
                      << "s ch=" << a.channels << " rate=" << a.sample_rate_hz
                      << " xruns=" << a.xruns << " | RMS=(";
            for (size_t ch = 0; ch < a.rms_dbfs.size(); ++ch) {
                std::cout << a.rms_dbfs[ch] << (ch + 1 < a.rms_dbfs.size() ? ", " : "");
            }
            std::cout << ") Peak=(";
            for (size_t ch = 0; ch < a.peak_dbfs.size(); ++ch) {
                std::cout << a.peak_dbfs[ch] << (ch + 1 < a.peak_dbfs.size() ? ", " : "");
            }
            std::cout << ") dBFS clipped=" << a.clipped_samples;
        } else {
            std::cout << "audio=none";
        }
        std::cout << " | ";
        if (v.ok) {
            std::cout << "video=" << v.frames_saved << " " << v.actual_format << " "
                      << v.width << "x" << v.height << " (" << v.meas_fps
                      << " fps, err=" << v.error_frames << ", " << avg_kb << " KB/f";
            if (v.actual_format == "YUYV") {
                std::cout << ", avgY=" << v.max_luma_mean << ", maxY=" << static_cast<int>(v.max_pixel_y);
            }
            std::cout << ")";
        } else {
            std::cout << "video=none";
        }
        std::cout << "\n";
    }
    if (audio_ok_indices.size() >= 2) {
        size_t iref = audio_ok_indices[0];
        std::cout << std::fixed << std::setprecision(2)
                  << "  [SYNC vs " << cams[iref].name << "]:";
        for (size_t k = 1; k < audio_ok_indices.size(); ++k) {
            size_t idx = audio_ok_indices[k];
            double sto = (a_stats[idx].est_t0_mono_s - a_stats[iref].est_t0_mono_s) * 1000.0;
            double sro = a_stats[idx].ppm_vs_monotonic - a_stats[iref].ppm_vs_monotonic;
            std::cout << " " << cams[idx].name << "=(" << sto << " ms, " << sro << " ppm)";
        }
        std::cout << "\n";
    }
    return 0;
}
