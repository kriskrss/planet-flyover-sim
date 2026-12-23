"""Build narration.wav offline with the macOS voice, one line per cue time."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

VOICE = sys.argv[1] if len(sys.argv) > 1 else "Daniel"
LINES = [
    (0.25, "What would it feel like to fall into TON 6 18?"),
    (4.0, "This black hole holds about fifty billion Suns."),
    (7.6, "Its horizon is thirty times wider than the orbit of Neptune."),
    (12.3, "Now, let go."),
    (15.2, "From here, the fall takes about a year."),
    (19.9, "You speed up, and the light ahead turns blue."),
    (24.6, "And when you cross the horizon?"),
    (28.2, "If you survived the heat, you would feel nothing."),
    (32.0, "No wall. No jolt. You just can never leave."),
]
RATE, TOTAL = 48000, 36.0
out = np.zeros(int(RATE * TOTAL))
with tempfile.TemporaryDirectory() as tmp:
    for i, (start, text) in enumerate(LINES):
        wav = Path(tmp) / f"{i}.wav"
        subprocess.run(["say", "-v", VOICE, "-r", "168", "-o", str(wav),
                        f"--data-format=LEI16@{RATE}", text], check=True)
        audio, _ = sf.read(wav)
        a = int(start * RATE)
        end = start + len(audio) / RATE
        limit = LINES[i + 1][0] if i + 1 < len(LINES) else TOTAL
        if end > limit:
            raise SystemExit(f"line {i} ends {end:.2f}s, past {limit}s")
        out[a:a + len(audio)] = audio
        print(f"{start:5.2f}-{end:5.2f}  {text}")
sf.write(Path(__file__).parent / "narration.wav", out, RATE)
