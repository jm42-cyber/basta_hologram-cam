# Hologram Glitch Band

Real-time webcam hand-effect system. Show **both hands** to camera and a
glowing **ribbon stretches between your fingertips** — the four corners
lock exactly onto your thumb-tip / index-tip landmarks (no floating gap),
while the body of the ribbon ripples with a traveling wave, so it flexes
and undulates like a living band instead of a flat rigid shape. Move your
hands apart and it stretches; bring them together and it slackens. With
only one hand visible, it falls back to a per-finger stretch effect on
that hand alone.

Pinch (thumb + index finger, either hand) to cycle through 11 effects:
`hologram`, `particle_trail`, `chromatic_aberration`, `starfield`, `plasma`,
`wireframe_3d`, `energy_pulse`, `datamosh`, `night_vision`, `noir`,
`duotone`.

## Setup

```bash
# from inside this folder
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# (if blocked) run once: Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

pip install -r requirements.txt

# one-time: fetch the hand landmark model file (new MediaPipe Tasks API needs this)
python download_model.py
```

## Run

```bash
python main.py
```

## Controls

| Key | Action |
|-----|--------|
| `c` | switch camera |
| `n` | next effect (manual) |
| `p` | previous effect (manual) |
| `d` | toggle green debug outline |
| `q` | quit |
| pinch (thumb+index, held ~3 frames) | auto-cycle to next effect |

Show both hands to camera for the band effect; one hand alone falls back
to the per-finger stretch.

## How the stretch works

`gestures.build_stretch_polygon()` builds the effect region from your wrist
and finger joints. For each finger it measures the tip-to-knuckle distance
relative to your hand size — the more extended a finger is, the further a
point gets projected **past** the fingertip in that finger's direction.
Curled fingers contribute no extra length, so the polygon hugs the palm.
This is what `effects.py` uses as the mask for every effect, so effects
visually trail off your extended fingers instead of covering the whole
frame.

## Notes

- This uses MediaPipe's newer **Tasks API** (`HandLandmarker`), not the old
  `mp.solutions.hands` shortcut — recent MediaPipe releases (0.10.30+)
  removed that legacy API entirely. That's why `download_model.py` exists:
  the Tasks API needs an actual `.task` model file on disk instead of
  bundling everything inside the package.
- If `download_model.py` fails to fetch the file (network/firewall issue),
  you can manually download it from
  `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`
  and place it in this folder as `hand_landmarker.task`.
- Tune `STRETCH_MULTIPLIER` and `CURL_FLOOR` in `gestures.py` to make the
  stretch more/less dramatic.
