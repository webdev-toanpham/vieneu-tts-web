"""Reference values of VieNeu-TTS v3 Turbo's numpy side (speaker anchor, prompt embeddings)
for the tests of its TypeScript port (src/model.ts). Run from a VieNeu-TTS checkout, with
its environment:

    cd path/to/VieNeu-TTS && .venv/bin/python path/to/vieneu-tts-web/scripts/make-model-fixtures.py

Writes test/fixtures/model.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine  # noqa: E402

here = Path(__file__).resolve().parent
out = here / "../test/fixtures/model.json"
voices = json.loads(Path("src/vieneu/assets/voices_v3_turbo.json").read_text())
PHONEMES = "bˈuə4j sˈaːɜŋ hˈom ˈəɪɜ, sˈyəŋ mˈu2 fˈu4 kˈiɜn kˈaː4 tˈuŋ lˈu5ŋ."

eng = OnnxV3LiteEngine(onnx_subfolder="onnx_int8")
fixture = {"heads": {k: list(v.shape) for k, v in np.load(eng._fetch("pnnbao-ump/VieNeu-TTS-v3-Turbo", ["vieneu_v3_heads.npz"], "onnx_int8") / "vieneu_v3_heads.npz").items()}, "voices": []}
for name in [voices["default_voice"], "Mai Anh"]:
    preset = voices["presets"][name]
    anchor = eng._speaker_anchor(np.asarray(preset["speaker_emb"], np.float32))
    rows = eng._build_rows(PHONEMES, np.asarray(preset["codes"]), eng._resolve_style_id())
    emb = eng._embed_rows(rows, anchor)[0]
    fixture["voices"].append({
        "name": name,
        "anchor": anchor.tolist(),
        "phonemes": PHONEMES,
        "promptLength": int(emb.shape[0]),
        # a text row, the first and the last reference row
        "rows": {str(i): emb[i, :16].tolist() for i in [0, len(rows) - len(preset["codes"]), len(rows) - 1]},
    })

out.write_text(json.dumps(fixture, ensure_ascii=False) + "\n")
print(f"wrote {out.resolve()}")
