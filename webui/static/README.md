# Manual browser smoke test

- Start the server with `8d-web` and open `http://127.0.0.1:8000`.
- Confirm a SOFA file appears in the profile selector, or upload one using the empty-state control.
- Choose a short audio file, confirm its filename and duration, and leave **Preview 15 s** enabled.
- Select a preset, adjust a slider, then render.
- Confirm progress reaches completion, the audio preview plays, and the canvas shows alternating left/right energy bars.
- Seek in the audio and confirm the scanline follows playback (or updates on time changes when reduced motion is enabled).
- Download the rendered result and confirm it plays; try WAV if the browser does not support the selected format.
