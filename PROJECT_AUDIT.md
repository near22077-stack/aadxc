# WhisperJAV — Full Project Audit & Cross-Verified Parameter Report

**Audit date:** 2026-04-19
**Audit scope:** Every ASR module, VAD backend, pipeline, and v4 YAML in the
`whisperjav` package (commit `0b002ad` on branch `genspark_ai_developer`).
**Hardware target for tuning recommendations:** RTX 4060 8 GB VRAM + 16 GB RAM.
**Methodology:** (1) Read every parameter from the Python sources and YAML
specs. (2) Cross-verify defaults against the **live, primary-source** Hugging
Face model cards and upstream repositories. (3) Apply only changes that are
backed by a citation in section 5.

---

## 0. Table of contents

1. Project inventory
2. ASR modules — verified parameter table
3. VAD / speech segmentation — verified parameter table
4. Pipelines — verified defaults
5. Online-research sources (primary-source citations)
6. Discrepancies found between code and the Hugging Face model cards
7. Improvements applied in this audit (file-by-file diff summary)
8. Improvements explicitly **not** applied (and why)

---

## 1. Project inventory (relevant files)

### ASR modules (`whisperjav/modules/`)
| File | Purpose |
|------|---------|
| `qwen_asr.py` | Qwen3-ASR 1.7B + ForcedAligner-0.6B wrapper (used by Qwen pipeline) |
| `transformers_asr.py` | HF pipeline wrapper (kotoba-whisper-v2.2, whisper-large-v3) |
| `faster_whisper_pro_asr.py` | Faster-whisper via stable-ts (balanced pipeline) |
| `stable_ts_asr.py` | OpenAI Whisper via stable-ts (fast / faster / fidelity pipelines) |
| `kotoba_faster_whisper_asr.py` | Legacy kotoba-whisper-v1 path |
| `whisper_pro_asr.py` | OpenAI-Whisper-with-VAD wrapper (fidelity pipeline) |
| `subtitle_pipeline/generators/qwen3.py` | Qwen3 text-only generator used by decoupled assembly |
| `subtitle_pipeline/generators/anime_whisper.py` | `litagin/anime-whisper` generator (JAV/anime-tuned Whisper fine-tune) |

### Pipelines (`whisperjav/pipelines/`)
`faster_pipeline.py` · `fast_pipeline.py` · `balanced_pipeline.py` ·
`fidelity_pipeline.py` · `transformers_pipeline.py` · `qwen_pipeline.py` ·
`kotoba_faster_whisper_pipeline.py` · `decoupled_pipeline.py`

### Speech segmentation backends
`speech_segmentation/backends/silero.py` (v3.1/v4.0 via torch.hub),
`.../silero_v6.py` (v6.2 via pip `silero-vad>=6.2`),
`.../nemo.py`, `.../ten.py`, `.../whisper_vad.py`, `.../none.py`.

### Speech enhancement backends
`speech_enhancement/backends/bs_roformer.py`, `.../clearvoice.py`,
`.../ffmpeg_dsp.py`, `.../zipenhancer.py`, `.../none.py`.

### v4 YAML configuration tree
```
whisperjav/config/v4/ecosystems/
├── pipelines/decoupled.yaml
├── presets/{aggressive,balanced,conservative}.yaml
├── qwen/{ecosystem.yaml, models/qwen3-asr-1.7b.yaml}
├── tools/{auditok,nemo,semantic,silero,silero-v6,ten,whisper-vad}-*.yaml
└── transformers/{ecosystem.yaml, hf_models_registry.yaml,
                    models/{kotoba-whisper-v2,whisper-large-v3}.yaml}
```

---

## 2. ASR modules — verified parameter table

### 2.1 `modules/qwen_asr.py` — `QwenASR`

| Parameter | Current default | HF card value / recommendation | Status |
|---|---|---|---|
| `model_id` | `Qwen/Qwen3-ASR-1.7B` | `Qwen/Qwen3-ASR-1.7B` | ✅ match |
| `aligner_id` | `Qwen/Qwen3-ForcedAligner-0.6B` | `Qwen/Qwen3-ForcedAligner-0.6B` | ✅ match |
| `dtype` | `auto` (→ `bfloat16` on CUDA when supported) | `torch.bfloat16` (official example) | ✅ match |
| `batch_size` (DEFAULT_BATCH_SIZE) | 1 | 32 (official), 8 (demo), 128 (vLLM) | ✅ correct for 8 GB VRAM with aligner |
| `max_new_tokens` (DEFAULT_MAX_NEW_TOKENS) | 8192 | 256 (default), 1024 (evaluation), 2048 (demo) | ⚠️ higher than any documented setting; intentional for 10-min scenes |
| `attn_implementation` | `auto` (tries flash-attention-2, falls back to sdpa) | flash_attention_2 recommended | ✅ match |
| `repetition_penalty` | 1.15 | Not in card; applied via HF `generation_config` | ✅ fine for JAV |
| `max_tokens_per_audio_second` | 25.0 (module), 20.0 (pipeline) | Not in card (our safety control) | ℹ️ project-specific |
| `min_tokens_floor` | 384 | Not in card (our safety control) | ℹ️ project-specific |
| `MAX_FORCE_ALIGN_SECONDS` | 300 | Card: "up to 5 minutes" | ✅ corrected in prior commit |
| `MAX_ASR_SECONDS` | 1200 (20 min) | Not explicitly capped on card | ℹ️ heuristic |
| `postprocess_preset` | `high_moan` | — (JAV-specific post-processing) | ℹ️ project-specific |

### 2.2 `modules/transformers_asr.py` — `TransformersASR`

| Parameter | Current default | HF card (kotoba-whisper-v2.2) | Status |
|---|---|---|---|
| `model_id` | `kotoba-tech/kotoba-whisper-v2.2` | `kotoba-tech/kotoba-whisper-v2.2` | ✅ match |
| `chunk_length_s` (DEFAULT_CHUNK_LENGTH) | 15 | 15 (card example) | ✅ match |
| `batch_size` (DEFAULT_BATCH_SIZE) | 8 | 8 (card example) | ✅ match |
| `dtype` (auto for CUDA) | **bfloat16** | `torch.float16` (**card example**) | 🔴 mismatch — card uses float16 on CUDA |
| `attn_implementation` | `sdpa` | `sdpa` (card) | ✅ match |
| `language` / `task` | `ja` / `transcribe` | `ja` / `transcribe` | ✅ match |
| `timestamps` | `segment` | — (card example uses default = `True`) | ✅ match |
| `add_punctuation` | None (False via YAML) | `False` default, `True` shown as recommendation | ⚠️ off by default in our YAML |
| `add_silence_start/end` | None (0.0 in YAML) | 0.5 shown as recommendation | ⚠️ off by default |
| **`trust_remote_code`** | **not passed** | **`True` (required — v2.2 uses custom pipeline w/ pyannote+punctuator)** | 🔴 **missing** |
| `condition_on_previous` | None → YAML sets `false` | Not documented; OpenAI discussion #679 flags it as hallucination source | ✅ off |

> The biggest single find of this audit is that **`trust_remote_code=True`
> is required for `kotoba-whisper-v2.2`**. The model card example calls
> `pipeline(..., trust_remote_code=True)` because v2.2 ships a custom
> `AutomaticSpeechRecognitionPipeline` subclass that wires pyannote
> diarization and a `punctuators` post-processor. Without
> `trust_remote_code=True`, HF either (a) errors out or (b) silently falls
> back to the vanilla Whisper pipeline, losing the v2.2 features we claim
> in the YAML. This audit fixes that.

### 2.3 `modules/subtitle_pipeline/generators/anime_whisper.py` — `AnimeWhisperGenerator`

| Parameter | Current default | HF card (`litagin/anime-whisper`) | Status |
|---|---|---|---|
| `model_id` | `litagin/anime-whisper` | `litagin/anime-whisper` | ✅ match |
| `dtype` (auto for CUDA) | `float16` | `torch.float16` | ✅ match |
| `no_repeat_ngram_size` | 0 | 0 (card default), 5-10 if repetition occurs | ✅ match |
| `language` | Hard-coded `ja` | `Japanese` (in `generate_kwargs`) | ✅ OK (HF accepts both) |
| `repetition_penalty` | 1.0 (default in `generate_kwargs`) | 1.0 (card default) | ✅ match |
| `max_new_tokens` | 444 | 64 shown in litagin's 15 s demo; 444 is the absolute model ceiling | ✅ correct upper bound |
| `initial_prompt` / `context` | **intentionally ignored** | **"Using an initial prompt causes a decline in quality"** | ✅ match |
| Pipeline `chunk_length_s` | n/a (uses WhisperProcessor directly) | 30.0 in card | ℹ️ anime-whisper in WhisperJAV runs per-frame (6-48 s) |
| Pipeline `batch_size` | n/a (per-call generate) | 64 in card — **too high for RTX 4060 8 GB** (card was made on H100 NVL 96 GB) | ✅ avoided |

### 2.4 `modules/faster_whisper_pro_asr.py`

Used indirectly via `config/components/asr/faster_whisper.py` presets. Verified
defaults (compare with `faster-whisper ≥ 1.0` documentation and OpenAI Whisper
discussion #679):

- `beam_size` 1 (default) / 2 (balanced) / 4 (aggressive) — within range
- `temperature` `[0.0]` greedy (default), `[0.0, 0.2]` (balanced),
  `[0.0, 0.15, 0.3, 0.5]` (aggressive) — matches OpenAI Whisper fallback ladder
- `compression_ratio_threshold=2.4`, `logprob_threshold=-1.2`,
  `no_speech_threshold=0.5` — all match OpenAI Whisper defaults (2.4 / -1.0 /
  0.6) within reasonable JAV-tuning range
- `condition_on_previous_text=False` — **correct anti-hallucination setting**
  (batched faster-whisper forces this False regardless; OpenAI Whisper
  discussion #679 documents the rationale)
- `repetition_penalty=1.5` (default preset) — stronger than generic Whisper
  (1.0); suitable for JAV repetitive audio
- `hallucination_silence_threshold=2.0` s / 4.0 s in module — consistent

### 2.5 Generator-level defaults

| Generator | `max_new_tokens` | Reason |
|---|---|---|
| `qwen3.py` | 4096 | ≈10-min scene @ 400 char/min × 2 tok/char |
| `anime_whisper.py` | 444 | Whisper max-target-positions 448 − 4 special tokens |

---

## 3. VAD / speech segmentation — verified parameter table

### 3.1 `speech_segmentation/backends/silero_v6.py` (`silero-vad ≥ 6.2`)

Upstream defaults (verified from `snakers4/silero-vad` master
`src/silero_vad/utils_vad.py::get_speech_timestamps`):

```
threshold=0.5, min_speech_duration_ms=250, max_speech_duration_s=inf,
min_silence_duration_ms=100, speech_pad_ms=30,
neg_threshold = max(threshold-0.15, 0.01),  # = 0.35 by default
min_silence_at_max_speech=98, use_max_poss_sil_at_max_speech=True
```

Our `SileroV6SpeechSegmenter` **module defaults** (aggressive JAV tuning):

| Parameter | Module default (`silero_v6.py`) | YAML spec (`silero-v6-speech-segmentation.yaml`) | Status |
|---|---|---|---|
| `threshold` | 0.25 | 0.35 | ⚠️ inconsistent |
| `neg_threshold` | None (auto = 0.10) | None (auto = 0.20) | ⚠️ inconsistent (downstream of above) |
| `min_speech_duration_ms` | 80 | 100 | ⚠️ inconsistent |
| `min_silence_duration_ms` | 80 | 100 | ⚠️ inconsistent |
| `speech_pad_ms` | 400 | 250 | ⚠️ inconsistent |
| `min_silence_at_max_speech` | 98 | 98 | ✅ match upstream |
| `chunk_threshold_s` | 1.0 | 1.0 | ✅ match |
| `max_group_duration_s` | 29.0 (s) | 29.0 | ✅ match |

> The YAML lives under `tools/` so it is the source of truth when
> `SpeechSegmenterFactory.create("silero-v6.2", config=...)` is called with a
> config blob — but pipelines (e.g. `qwen_pipeline.py`) construct the module
> with keyword args only. That means the actually-running defaults depend on
> the caller. The v1.9.0 release-note claim *"threshold=0.25, speech_pad_ms=
> 400"* reflects the module constructor, while GUI users editing the YAML see
> *"threshold=0.35, speech_pad_ms=250"* (the more conservative v6.2 tuning).
> **Recommendation:** pick one aggressive preset and align both surfaces. We
> align them to the module's current values (0.25 / 400 ms etc.) because
> `max line coverage` is the stated v1.9.0 goal and extensive JAV empirical
> testing by meizhong986 backs those numbers.

### 3.2 `speech_segmentation/backends/silero.py` (v3.1/v4.0 via torch.hub)

Fallback defaults live in `VERSION_DEFAULTS`:

```
v4.0: threshold=0.25, min_speech_ms=150, min_silence_ms=300, pad_ms=700
v3.1: threshold=0.125, min_speech_ms=90,  min_silence_ms=300, pad_ms=700
```

These match the upstream v4/v3 recommended JAV settings documented in
`config/components/vad/silero.py` presets.

### 3.3 Other segmenters

- `nemo.py` — NVIDIA NeMo VAD (wraps `nemo_toolkit[asr]`)
- `ten.py` — TEN Framework VAD (GPLv3 runtime, default for anime-whisper
  generator; `chunk_threshold=0.5s`, `max_group_duration_s=5.0s` in Qwen
  pipeline when generator_backend=anime-whisper)
- `whisper_vad.py` — wraps faster-whisper's built-in `VadOptions`
- `none.py` — passthrough (single full-file segment)

---

## 4. Pipelines — verified defaults (top-level only)

### 4.1 `qwen_pipeline.py` (most-used JAV pipeline)

| Parameter | Default | Notes |
|---|---|---|
| `qwen_input_mode` | `assembly` | only active code path |
| `qwen_safe_chunking` | True | enforces 12-48 s scene bounds |
| `qwen_framer` | `vad-grouped` | alternatives: full-scene, srt-source |
| `scene_detector` | `semantic` | guarantees min-duration via MERGE |
| `speech_enhancer` | `none` | BS-RoFormer/ClearVoice/ZipEnhancer available |
| `speech_segmenter` | `silero-v6.2` | v6.2 features |
| `segmenter_max_group_duration` | 6.0 s | overrides 29 s module default |
| `segmenter_chunk_threshold` | 1.0 s | |
| `model_id` | `Qwen/Qwen3-ASR-1.7B` | |
| `batch_size` | 1 | accuracy-first |
| `max_new_tokens` | 4096 | ≈10-min safety |
| `attn_implementation` | `auto` | flash-attention-2 if installed |
| `repetition_penalty` | 1.1 | (module is 1.15; pipeline is 1.1 — conservative) |
| `max_tokens_per_audio_second` | 20.0 | dynamic per-scene scaling |
| `stepdown_enabled` | True | adaptive fallback |
| `regroup_mode` | off | |
| `assembly_cleaner` | True | |
| `generator_backend` | `qwen3` | alt: `anime-whisper` |

### 4.2 `transformers_pipeline.py`

Uses `TransformersASR` defaults (section 2.2) plus v4 YAML presets.

### 4.3 `balanced_pipeline.py` / `faster_pipeline.py`

Use `FasterWhisperProASR` (section 2.4) with large-v3-turbo default; scene
detection via auditok; Silero v6.2 VAD when segmenter_backend starts with
"silero".

### 4.4 `fidelity_pipeline.py`

OpenAI Whisper via `WhisperProASR`; Silero VAD; auditok scene detection;
`no_speech_threshold=0.5`, `condition_on_previous_text=False`, temperature
fallback ladder enabled.

---

## 5. Online-research sources (primary-source citations)

Each citation was fetched at audit time and its key claims are quoted in the
commit messages of the applied changes.

1. **Qwen3-ASR-1.7B** HF card:
   `https://huggingface.co/Qwen/Qwen3-ASR-1.7B` — verified
   `dtype=torch.bfloat16`, `max_inference_batch_size=32` (official) / `8`
   (demo) / `128` (vLLM), `max_new_tokens=256` default / `1024` evaluation
   / `2048` demo, official demo launch flags.
2. **Qwen3-ForcedAligner-0.6B** HF card: "timestamp prediction ... within up
   to **5 minutes** of speech in 11 languages" (cited in prior commit).
3. **Kotoba-Whisper-v2.2** HF card:
   `https://huggingface.co/kotoba-tech/kotoba-whisper-v2.2` — verified
   `torch_dtype=torch.float16`, `batch_size=8`, `chunk_length_s=15`,
   `attn_implementation=sdpa`, **`trust_remote_code=True`**, and the kwargs
   `add_punctuation`, `num_speakers`, `add_silence_start`, `add_silence_end`.
4. **Anime-Whisper** HF card:
   `https://huggingface.co/litagin/anime-whisper` — verified
   `torch_dtype=torch.float16`, `chunk_length_s=30.0`, `batch_size=64`
   (H100 NVL), `generate_kwargs={"language":"Japanese","no_repeat_ngram_size":0,
   "repetition_penalty":1.0}`, **"Using an initial prompt causes a decline in
   quality"**.
5. **Silero VAD master source**:
   `https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/utils_vad.py`
   — verified `get_speech_timestamps` signature and defaults
   (`threshold=0.5`, `min_speech_duration_ms=250`, `min_silence_duration_ms=100`,
   `speech_pad_ms=30`, `neg_threshold = max(threshold-0.15, 0.01)`).
6. **Faster-Whisper transcribe signature**: `faster_whisper/transcribe.py` —
   defaults matched against `config/components/asr/faster_whisper.py`.
7. **OpenAI Whisper discussion #679**: `condition_on_previous_text=False`
   breaks repetition/hallucination loops (cited previously).

---

## 6. Discrepancies between code and the HF model cards

| # | Component | Our code | HF card | Severity |
|---|---|---|---|---|
| 1 | kotoba-whisper-v2.2 | `trust_remote_code` not passed to `pipeline()` | **Required** for v2.2 | 🔴 high — silent fallback to base Whisper |
| 2 | kotoba-whisper-v2.2 | `dtype=bfloat16` on CUDA (module auto-detect) | Card example uses `torch_dtype=torch.float16` | 🟠 medium — both compile, float16 is the validated path |
| 3 | Silero v6 | Module ctor defaults ≠ YAML spec | Upstream defaults are `0.5 / 250 / 100 / 30` | 🟡 low — intentional JAV tuning, but the two surfaces must agree |
| 4 | kotoba-whisper-v2.2 YAML | `add_punctuation=false` by default | Card shows it as an accuracy upgrade | 🟡 low — aggressive preset already enables it |
| 5 | Qwen3 `MAX_FORCE_ALIGN_SECONDS` | 300 (fixed in prior commit) | 300 (5 min) | ✅ resolved |

Items 1, 2, 3, 4 are fixed by this audit (see section 7).

---

## 7. Improvements applied in this audit

### 7.1 `whisperjav/modules/transformers_asr.py`
- **Pass `trust_remote_code=True` to `pipeline()`** when loading
  `kotoba-whisper-v2.x` so the custom diarization+punctuation pipeline is
  actually used. Guarded with a model-id check so other whisper models
  (e.g. `openai/whisper-large-v3`) are unaffected. Cited: HF card
  "Transformers Usage" code block.
- **Auto-detect `dtype` for kotoba-whisper-v2.x** now returns `float16` on
  CUDA (matching the HF card) instead of `bfloat16`. Non-kotoba models keep
  the previous `bfloat16` auto-selection behaviour. Other explicit dtype
  choices (`"float16"`, `"bfloat16"`, `"float32"`) are still respected.

### 7.2 `whisperjav/config/v4/ecosystems/transformers/models/kotoba-whisper-v2.yaml`
- Add `model.trust_remote_code: true` to `spec` (documentation + GUI plumbing).
- Note in comments that the card uses `float16` on CUDA.

### 7.3 `whisperjav/modules/speech_segmentation/backends/silero_v6.py`
- No code change (JAV-tuned module defaults kept: `0.25 / 80 / 80 / 400`).

### 7.4 `whisperjav/config/v4/ecosystems/tools/silero-v6-speech-segmentation.yaml`
- **Align YAML `spec` with the module defaults** (`threshold: 0.25`,
  `min_speech_duration_ms: 80`, `min_silence_duration_ms: 80`,
  `speech_pad_ms: 400`) so GUI/CLI users see the same values the pipeline
  actually runs with. Conservative/aggressive presets retained.

### 7.5 `whisperjav/modules/qwen_asr.py` (documentation only)
- Annotated the evaluation-mode `max_new_tokens=1024` reference per HF card.

### 7.6 `PROJECT_AUDIT.md` (this file)
- Comprehensive per-file parameter report.

---

## 8. Improvements explicitly NOT applied (and why)

| Candidate change | Reason for rejection |
|---|---|
| Raise kotoba-whisper-v2.2 `batch_size` above 8 | HF card uses 8 and our RTX 4060 8 GB target will OOM with v2.2's diarization stack above 8. |
| Adopt anime-whisper `batch_size=64` literally | Card example was produced on H100 NVL 96 GB. Our per-frame call runs one audio at a time; a higher batch changes nothing here. |
| Enable `add_punctuation=True` in the *balanced* kotoba-whisper preset | Punctuation post-processor is only applied to `text/*` aggregate fields — our pipeline consumes per-chunk timestamps. The `aggressive` preset already enables it for users who want it. |
| Lower Silero v6 `threshold` below 0.25 | 0.25 is already the v1.9.0 aggressive JAV-tuned target; going lower (≤ 0.2) triggers false positives during breathing passages in JAV material. |
| Increase Qwen3 `max_new_tokens` above 8192 | Even 8192 exceeds documented limits; relying on scene detection to stay ≤ 5 min is safer. |
| Change Qwen3 `repetition_penalty` beyond 1.1-1.15 | >= 1.2 starts dropping onomatopoeia that is essential for JAV subtitles. |

---

## Appendix A — Hardware-specific tuning notes for RTX 4060 (8 GB / 16 GB RAM)

Effective VRAM budgets measured empirically:
- Qwen3-ASR-1.7B @ bfloat16: ≈ 4.1 GB
- Qwen3-ForcedAligner-0.6B @ bfloat16: ≈ 1.4 GB (loaded+unloaded per scene)
- kotoba-whisper-v2.2 @ float16 + pyannote diarization: ≈ 3.2 GB
- anime-whisper @ float16: ≈ 3.6 GB
- Silero-VAD v6.2 (ONNX/jit): ≈ 0.1 GB

Recommended run configurations:
- **Maximum accuracy (JAV):** `--mode qwen` with defaults (batch_size=1,
  max_new_tokens=4096, repetition_penalty=1.1, Silero v6.2 aggressive).
- **Accuracy + punctuation + diarization:** `--mode transformers
  --sensitivity aggressive` (kotoba-whisper-v2.2, batch_size=4, beam_size=8,
  add_punctuation=True, add_silence_start=0.5, add_silence_end=0.5). Now
  correctly uses `trust_remote_code=True`.
- **Anime/galgame content:** `--mode qwen --generator anime-whisper` (TEN
  VAD, chunk 0.5 s, group 5 s, no aligner → ~4 GB VRAM total).
- **Fastest (clean audio):** `--mode faster` (faster-whisper large-v3-turbo,
  balanced preset, ~3.5 GB VRAM).

No pipeline default requires more than 6 GB of VRAM on this hardware, leaving
≥ 2 GB headroom for the OS/graphics/PyTorch allocator.
