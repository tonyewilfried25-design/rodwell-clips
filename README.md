# Rodwell Clips

**A local studio that turns long videos into vertical short clips for TikTok, Instagram Reels and YouTube Shorts.**

Add a video, check the live preview, and get finished clips with a hook, animated captions and smart framing. Everything runs on your own computer: your videos are not sent to a cloud service and there are no API costs.

![The studio with its live preview](docs/studio.png)

## What it does

**Finds the moments**
- Transcribes the speech, then a local language model picks the strongest moments
- Estimates how many good clips a video can give, and how long the work will take on your computer
- Can spread the clips over the whole video, open on the strongest line, or end in a seamless loop

**Writes hooks that are true to the clip**
- The model writes hooks the way a person would react to the clip
- Every hook goes through two checks: its words are compared with the transcript, then the model fact-checks it
- The sentence behind each hook is shown, so you can verify it in seconds

**Edits the video**
- Follows the person and keeps the head in the picture. When it is not sure, it shows the whole video
- Word-by-word captions, hook placement that avoids the face, blurred background, colour filters, bleeping of swear words
- Quality check before you download: cut sentences, text over a face, silence and more

**Helps you publish**
- Campaign profiles with required tags, credits and banned words, checked on every clip
- Ready-to-post texts for each platform, cover pictures and a ZIP export
- Learns from the views you enter and compares new clips with your own results

| Finished clips | Editing by text |
|---|---|
| ![Two finished clips](docs/clips.png) | ![Cutting a clip by selecting words](docs/review.png) |

*The screenshots use demo content.*

## How it works

```mermaid
flowchart LR
    A[Video] --> B[Speech to text<br/>Whisper or Parakeet]
    B --> C[Moments and hooks<br/>Ollama + Qwen 2.5]
    C --> D[Hook checks<br/>against the transcript]
    A --> E[Person tracking<br/>OpenCV DNN]
    D --> F[Rendering<br/>FFmpeg]
    E --> F
    F --> G[Quality check]
    G --> H[Clips, covers<br/>and post texts]
```

| Part | Technology |
|---|---|
| Backend | Python 3.11, FastAPI |
| Speech to text | faster-whisper, or NVIDIA Parakeet through sherpa-onnx (optional, English) |
| Moments, hooks, post texts | Ollama with any local chat model, for example Qwen 2.5 7B |
| Tracking and scene cuts | OpenCV DNN (MediaPipe selfie segmentation, YuNet faces), PySceneDetect |
| Video and sound | FFmpeg |
| Interface | HTML, CSS and JavaScript in one file, without a framework |
| Packaging | Docker |

## Getting started

*For evaluation only, see [Copyright](#copyright).*

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) and [Ollama](https://ollama.com/).

1. Download a language model:
   ```
   ollama pull qwen2.5:7b
   ```
2. Start the studio.

   **Windows:** double-click `Start Rodwell Clips.bat`.

   **macOS and Linux:**
   ```bash
   docker build -t rodwell-clips .
   docker run --rm -p 8000:8000 --add-host=host.docker.internal:host-gateway \
     -v "$PWD/data:/app/data" rodwell-clips
   ```
3. Open <http://localhost:8000>.

The first build downloads the tools and takes several minutes. Without Ollama the studio still works, but it chooses moments by sound and movement.

The studio is developed and used on Windows. The macOS and Linux commands have not been tested yet.

| Setting | Default | Meaning |
|---|---|---|
| `OLLAMA_URL` | `http://host.docker.internal:11434` | Address of Ollama |
| `OLLAMA_MODEL` | best installed model up to about 9B | Model to use |
| `WHISPER_MODEL` | `small` | Default speech model |

## Project layout

```
app.py                   Backend: queue, transcription, moments, hooks, tracking, rendering, API
static/index.html        The whole interface
models/                  Small tracking models
Dockerfile               Image with FFmpeg and the speech model
Start Rodwell Clips.bat  Starter for Windows
data/                    Created on first start: videos, clips and settings (never committed)
```

## Limits

- A 7B model can still write a weak or wrong hook, so read each one before you post
- Processing speed depends on your computer. A graphics card is not required
- The studio has no login. Run it on your own computer and do not open it to the internet
- Only use videos you have the right to edit and publish

## Credits

- Tracking models: [YuNet](https://github.com/opencv/opencv_zoo) (MIT) and [MediaPipe](https://github.com/google-ai-edge/mediapipe) selfie segmentation (Apache 2.0)
- Optional speech model: [NVIDIA Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) (CC BY 4.0), downloaded on request
- Interface fonts from Google Fonts
- Person in the screenshots: [Intel sample videos](https://github.com/intel-iot-devkit/sample-videos) (CC BY 4.0), edited

## Copyright

© 2026 RODWELLTECH. All rights reserved.

This code is shown for portfolio purposes only. You may read it, but you may not copy, change, sell or share it without written permission. The third-party parts listed under Credits keep their own licenses.
