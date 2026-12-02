# Bouncing Ring Composer

Music from bouncing balls. Rings of balls bounce at whole-number speeds, and every sound is triggered by them landing: each ring's note, the drone that swells as they come into step, the bass, and the drums.

Open `index.html` in a browser (or the GitHub Pages link) and press Play.

## Files

- `index.html`: the app (page, drawing and controls)
- `synth.js`: the sound engine (an AudioWorklet)
- `kit/`: the drum kits, all synthesised from scratch. The generic kit (no genre fixed) is at the top; each broad genre has its own kit in `kit/trance/`, `kit/techno/`, `kit/house/`, `kit/down/` and `kit/ambient/`, used when that genre is fixed or, with no genre fixed, when the music sits in that genre's part of the mood map (swapped in at a bar line). Each folder's `kit.js` holds the same sounds as base64, a fallback for when the `.wav` files can't be fetched (a page opened straight from disk)
- `tools/`: the Python (numpy/scipy) that makes the kits: `python3 make_kit2.py kit2 && python3 make_kits.py ../kit` rebuilds the kit folder; `audition.py` renders each kit through a model of the app's drum engine

No build step and no dependencies: it's plain HTML and JavaScript.
