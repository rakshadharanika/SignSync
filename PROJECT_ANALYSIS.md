# Project Analysis — SignSpeak (Existing Codebase Inspection)

**Inspection Date:** 2026-12-24  
**Project Root:** `Real-Time-Sign-Language-To-Voice-For-People-With-Hearing-And-Speech-Impairments-main/`

---

## 1. Project Structure Overview

The workspace contains a nested project directory using **React 18 + TypeScript + Vite 7 + Tailwind CSS + shadcn/ui** on the frontend and **Supabase Edge Functions (Deno/TypeScript)** for lightweight serverless helpers.

```
Real-Time-Sign-Language-To-Voice-For-People-With-Hearing-And-Speech-Impairments-main/
├── public/
│   ├── robots.txt
│   └── signs/alphabets/A.png ... Z.png   # 26 static reference images (ASL one-handed signs!)
├── src/
│   ├── components/
│   │   ├── ui/                           # ~49 shadcn/ui Radix primitives
│   │   ├── CameraPreview.tsx             # Standalone camera preview (unused in Index.tsx)
│   │   ├── Header.tsx                    # Top bar with SignSpeak branding + LanguageSelector
│   │   ├── LanguageSelector.tsx          # English (en), Tamil (ta), Hindi (hi)
│   │   ├── NavLink.tsx                   # Unused React Router NavLink wrapper
│   │   ├── SignDetection.tsx             # Webcam + MediaPipe Hands CDN + rule-based classifier
│   │   ├── StatusIndicator.tsx           # Status dot badge (idle/active/error/success)
│   │   ├── TextToSpeechButton.tsx        # Inline Web Speech API speak/stop button
│   │   ├── TextToVoice.tsx               # Textarea + Web Speech API controls
│   │   └── VoiceToText.tsx               # Web Speech Recognition (voice-to-text for hearing users)
│   ├── hooks/
│   │   ├── use-mobile.tsx
│   │   └── use-toast.ts
│   ├── integrations/supabase/
│   │   ├── client.ts                     # Supabase client configured from VITE_SUPABASE_* env vars
│   │   └── types.ts                      # Empty public schema (no database tables defined)
│   ├── pages/
│   │   ├── Index.tsx                     # Single-page landing view combining all components
│   │   └── NotFound.tsx                  # 404 fallback route
│   ├── types/speech.d.ts                 # TypeScript declarations for Web Speech Recognition API
│   ├── App.tsx                           # Router with only `/` and `*`
│   ├── index.css                         # Teal/amber CSS variables and utility classes
│   └── main.tsx                          # React entrypoint
├── supabase/
│   ├── config.toml                       # Functions: health, detect-sign, translate-text (verify_jwt=false)
│   └── functions/
│       ├── detect-sign/index.ts          # Rule-based Deno edge function (unused by frontend)
│       ├── health/index.ts               # Health check edge function
│       └── translate-text/index.ts       # Translation via Lovable AI Gateway + hardcoded fallback
├── .env                                  # Contains VITE_SUPABASE_* keys
├── package.json                          # React, Vite, MediaPipe npm pkgs, recharts, lucide-react, shadcn
└── README.md                             # Claims OpenCV + TensorFlow (not present in repo)
```

---

## 2. Frontend Inspection

- **Framework:** React 18.3.1, TypeScript 5.8.3, Vite 7.3.0, Tailwind CSS 3.4.17, shadcn/ui, `lucide-react`, `recharts` (already installed for charts!).
- **Routing:** `react-router-dom` v6 is installed, with only `/` and `*` configured.
- **Theme:** Currently uses a **Teal + Amber** palette (`--primary: 174 62% 32%`, `--accent: 38 92% 50%`), not the requested **light lavender and soft purple** theme.
- **Dependencies Status:** `node_modules/` is **not currently installed** in the project directory.

---

## 3. MediaPipe Hand Detection Inspection

In `src/components/SignDetection.tsx`:
- Although `@mediapipe/hands`, `@mediapipe/camera_utils`, and `@mediapipe/drawing_utils` are listed in `package.json`, the component dynamically injects a `<script>` tag from `https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/hands.min.js`.
- Options configured: `maxNumHands: 1`, `modelComplexity: 0`, `minDetectionConfidence: 0.5`, `minTrackingConfidence: 0.5`.
- **Important ISL limitation:** Indian Sign Language (ISL) uses **both hands** for most A–Z alphabet signs. Tracking only 1 hand cannot represent two-handed ISL signs.
- Draws 21 landmarks and green bone connections on a `<canvas>` element over the mirrored webcam feed.
- Throttles gesture classification to every 800 ms and requires 3 consecutive matching detections for stability.

---

## 4. Existing Sign Classification Logic (HONEST ASSESSMENT)

- **`src/components/SignDetection.tsx` (`classifyGesture`):**
  - **This is a purely rule-based heuristic classifier** using simple `if` statements comparing finger tip vs. PIP joint coordinates. It is **NOT** a trained CNN, SVM, MLP, or any machine learning model.
  - Hardcodes confidence scores (e.g., `0.9`, `0.85`, `0.8`). These are **not real ML probabilities**.
  - Assumes right-hand orientation (`thumbTip[0] > thumbIp[0]`).
  - Contains **multiple unreachable / shadowed branches**:
    - `indexExtended && extendedCount === 1` returns `"1"` before `"D"` and `"Z"` can ever trigger.
    - `thumbExtended && extendedCount === 0` returns `"YES"` before `"A"` can ever trigger.
    - `!thumbExtended && extendedCount === 0` returns `"10"` before `"NO"`, `"E"`, `"O"`, `"S"`, and `"T"` can ever trigger.
    - All 5 fingers extended returns `"Hello"` before `"C"` can ever trigger.
    - `indexExtended && middleExtended && extendedCount === 2` returns `"2"` before `"H"`, `"R"`, `"U"`, and `"V"` can ever trigger.
- **`supabase/functions/detect-sign/index.ts`:**
  - Also a **pure rule-based heuristic classifier** (not ML) with inverted thumb condition (`thumbTip[0] < landmarks[3][0]`) and unreachable `"1"`/`"2"` branches. It is **not invoked** by the frontend.
- **Reference Images (`public/signs/alphabets/A.png`–`Z.png`):**
  - Visual inspection of `A.png` and `B.png` confirms these are **one-handed ASL (American Sign Language)** reference images, **NOT** two-handed ISL (Indian Sign Language) signs. `SignDetection.tsx` line 799 also explicitly labels them `alt="ASL sign for ${currentGesture}"`.

---

## 5. Voice Output & Speech Features Inspection

- **`TextToVoice.tsx`:** Uses browser `window.speechSynthesis` with `en-US`, `ta-IN`, `hi-IN`. Supports Play, Stop, Clear, and basic error display. Lacks voice selection, rate/pitch sliders, and repeat button.
- **`TextToSpeechButton.tsx`:** Passes raw language code (`en`, `ta`, `hi`) to `utterance.lang` instead of proper BCP-47 locale (`en-IN`/`en-US`, `ta-IN`, `hi-IN`), which can degrade pronunciation on some browsers.
- **`VoiceToText.tsx`:** Working Web Speech Recognition component for hearing users (should be preserved!).

---

## 6. Supabase Integration Inspection

- `src/integrations/supabase/client.ts` connects to Supabase project `xmfhthhbxdcdascggdnv` using `.env` variables.
- `supabase/functions/translate-text/index.ts` translates English signs into Tamil (`ta`) and Hindi (`hi`) via Lovable AI Gateway if `LOVABLE_API_KEY` is configured on Supabase, with a hardcoded fallback dictionary for `Hello`, `Yes`, `No`, `Thank You`, `I Love You`, `I`, and `You`.
- `supabase/functions/health/index.ts` returns JSON health status.
- `supabase/functions/detect-sign/index.ts` exists as a legacy rule-based function.
- **Preservation plan:** Keep all existing Supabase files and translation invocation intact; gracefully fall back when Supabase is unreachable or offline.

---

## 7. Identified Bugs & Missing Features

### Existing Bugs
1. `<video>` element in `SignDetection.tsx` is visible at `top-3 right-3` (`w-40 h-28`) instead of hidden, overlapping the detected gesture badge positioned at `top-3 right-3`.
2. Shadowed/unreachable rules in `classifyGesture()` prevent most alphabet letters and `"NO"` from ever being returned.
3. `SignDetection.tsx` footer claims `"Thank You"` is supported, even though no rule returns `"Thank You"`.
4. `TextToSpeechButton.tsx` uses raw 2-letter codes (`en`, `ta`, `hi`) instead of full BCP-47 tags.
5. `README.md` mentions OpenCV and TensorFlow, which are absent from the project.
6. `public/signs/alphabets/*.png` are ASL images mixed into an ISL project without clear labeling.
7. `node_modules` is missing.

### Missing Features (Required for Final-Year Engineering Project)
1. Verified Indian Sign Language (ISL) dataset registry, loader, integrity checker, and documentation.
2. MediaPipe landmark extraction pipeline (21 landmarks/hand, 1 or 2 hands, coordinate normalization, fixed-length sequences for dynamic signs, corrupted file detection).
3. Three real ML models: **SVM** (`scikit-learn`), **MLP** (`scikit-learn`), and **1D-CNN** (`TensorFlow/Keras` for ordered landmark sequences).
4. Leak-free training & evaluation pipeline (signer/session-aware splitting where metadata allows, real accuracy, precision, recall, F1, confusion matrix, training/prediction time, model file size).
5. FastAPI Python inference & management backend with full REST APIs.
6. Full multi-page frontend in **light lavender & soft purple theme** with all 7 required pages:
   - Home Dashboard
   - Live Sign Detection (ML + rule-based baseline option, 2-hand MediaPipe support, sequence buffer for 1D-CNN)
   - Text to Speech (enhanced with repeat, rate/pitch/voice controls, preserving VoiceToText)
   - Model Comparison (real metrics, Recharts visualizations, confusion matrices)
   - Dataset Information
   - Model Management
   - About Project
7. Comprehensive Windows 11 beginner-friendly documentation.
