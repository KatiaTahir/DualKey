# DualKey

Face + voice login for mobile banking, with liveness and anti-spoofing checks.
Built by Katia Tahir, Lewan Mahmood and Vina Fryad.

A user logs in by doing 4 random head/eye movements in front of the camera and then reading out random digits.
Access is granted only if the face matches, the voice matches, and the liveness checks pass.

## How it works

| Part | What it does |
|---|---|
| ArcFace | face embedding (who you are) |
| MediaPipe + MTCNN | finds the face and its landmarks (head turns, blinks) |
| MiniFASNet | detects printed photos and screens (face anti-spoofing) |
| ECAPA-TDNN | voice embedding (who is speaking) |
| Whisper base.en | checks that the right digits were spoken |
| AASIST | flags synthetic / replayed voices |

Decision rule: liveness passed **and** face score ≥ 0.230 **and** voice score ≥ 0.225 **and** the claimed user is the
best match by a margin of 0.05.

Tested on VoxCeleb2 (35 unseen people): 0 false accepts out of 54,026 impostor tries, 1.76% false rejects,
about 1.3 s per login.

## Project layout

```
backend/    FastAPI server and the recognition engine (Python)
frontend/   website (Preact + TypeScript, built into frontend/dist)
eval/       evaluation and spoof-test scripts
models/     AI model weights (not in this repo, see below)
```

## Running it (Windows)

1. Get the `models/` folder (about 500 MB) from the team. GitHub does not allow files this big, so it is shared
   separately as part of the full zip.
2. Put it in the project folder so you have `DualKey/models/...`.
3. Double-click `SETUP_AND_RUN.bat`. The first run installs Python 3.12 and the libraries (10-20 minutes).
4. The browser opens http://127.0.0.1:8600. Allow the camera and microphone, enroll, then log in.

Run the tests with `python -m pytest` inside `backend/`.
