# BetterMic — Student Film ("Pocket Boom") Vision

## Core Pitch
A group of students finds a great film location, but the room audio on the camera phone sounds bad. They scatter 3–5 of their own phones out of frame around the room, tap Record, chirp at the start and end of each take, and film normally. Afterward, a GPU server matches all tracks automatically and returns boom-like isolated dialogue synced to their video.

```mermaid
flowchart LR
    SET["On Set: Camera films in normal app + 3-5 friend phones record continuously + Action/Cut Chirps"] --> UP["Auto-Upload: Phones upload full lossless audio when back on 5G/Wi-Fi + Editor drops video"]
    UP --> GPU["GPU Server: Acoustic Take ID matches tracks + <10 us clock lock + Dereverb/Beamform/Denoise"]
    GPU --> OUT["Web Result: Browser volume sliders -> Ready MP4 + Per-Actor & Ambience WAV Stems"]
```

## Locked-In High-Level Decisions

1. **Bring-Your-Own Mixed Phones:** Students use their own personal iPhones and Androids with zero custom OS setup. The "all-devouring amoeba" pool also accepts dedicated Pixel 4 phones, Raspberry Pi USB webcams, or any other raw audio source.
2. **Normal Camera App for Video:** The camera operator shoots video in their preferred Camera app (or any dedicated camera). BetterMic detects the acoustic chirps in the video's scratch audio and swaps in the cleaned audio track later.
3. **Zero-Pairing On-Set Capture:** Phones do not pair over Wi-Fi, hotspot, or Bluetooth on location. Each student taps Record locally, and acoustic chirps handle all synchronization and take matching.
4. **Minimal Native Multi-Mic Footprint:** Use the lightest install that unlocks raw multi-mic hardware on each phone: an **iOS App Clip** (launched from a QR code with no App Store install, using native stereo `AVAudioSession`) and a **tiny `<1 MB` native Android app** (`UNPROCESSED` multi-mic).
5. **Continuous Scene Rolling + Cloud Slicing:** Hidden helper phones roll continuously across 5–10 takes (15–30 minutes) so nobody touches hidden phones between takes. The director plays an **Action Chirp** and **Cut Chirp** (encoding an acoustic Take ID) inside each camera take. Phones upload the full continuous recording when back online, and the server slices and matches each take automatically.
6. **Zero Actor Ritual by Default:** Learn each actor's spatial signature automatically from their solo lines and video lip motion. Keep an optional 5-second *"each actor says Ready"* check-in for loud or heavy-overlap scenes.
7. **Maximum Voice Isolation + Separate Ambience:** Strip background noise and room echo from spoken dialogue as aggressively as possible. Output the removed room and prop sound on a separate ambience/Foley track so editors can add room sound back if desired.
8. **Instant Video + Pro Stems:** Return a ready-to-use `.MP4` with clean dialogue already swapped in, plus downloadable WAV stems (per-actor dialogue and ambience/Foley), with simple browser volume sliders before download.
