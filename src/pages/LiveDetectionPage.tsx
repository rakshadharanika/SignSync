import { useCallback, useEffect, useRef, useState } from "react";
import {
  Camera,
  CameraOff,
  Hand,
  Loader2,
  Trash2,
  AlertTriangle,
  Sparkles,
  Volume2,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { StatusIndicator } from "@/components/StatusIndicator";
import { TextToSpeechButton } from "@/components/TextToSpeechButton";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { cn } from "@/lib/utils";
import { api, ModelInfo } from "@/lib/api";
import {
  DEFAULT_SEQUENCE_LENGTH,
  drawHandOverlay,
  NormalizedLandmark,
  packHandsFeatureVector,
  SequenceBuffer,
} from "@/lib/landmarks";
import { BASELINE_SUPPORTED_SIGNS, classifyRuleBaseline } from "@/lib/ruleBaseline";
import { supabase } from "@/integrations/supabase/client";

interface LiveDetectionPageProps {
  language: string;
  onDetectedTextChange?: (text: string) => void;
}

const BCP47_MAP: Record<string, string> = {
  en: "en-IN",
  ta: "ta-IN",
  hi: "hi-IN",
};

export function LiveDetectionPage({
  language,
  onDetectedTextChange,
}: LiveDetectionPageProps) {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>("rule_based");
  const [backendOnline, setBackendOnline] = useState<boolean>(false);

  const [isActive, setIsActive] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [handCount, setHandCount] = useState(0);
  const [currentSign, setCurrentSign] = useState<string>("");
  const [confidence, setConfidence] = useState<number>(0);
  const [topPreds, setTopPreds] = useState<Array<{ label: string; confidence: number }>>([]);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [detectedText, setDetectedText] = useState<string>("");
  const [bufferFill, setBufferFill] = useState<number>(0);

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const handsRef = useRef<any>(null);
  const animRef = useRef<number | null>(null);
  const lastPredTimeRef = useRef<number>(0);
  const inFlightRef = useRef<boolean>(false);
  const seqBufferRef = useRef<SequenceBuffer>(
    new SequenceBuffer(DEFAULT_SEQUENCE_LENGTH)
  );
  const lastCandidateRef = useRef<string>("");
  const stableCountRef = useRef<number>(0);
  const lastAppendedRef = useRef<string>("");

  const activeModelRef = useRef<string>(selectedModelId);
  const languageRef = useRef<string>(language);
  useEffect(() => {
    activeModelRef.current = selectedModelId;
  }, [selectedModelId]);
  useEffect(() => {
    languageRef.current = language;
  }, [language]);

  // Load available models from backend
  useEffect(() => {
    let cancelled = false;
    const loadModels = async () => {
      try {
        const res = await api.getModels();
        if (!cancelled) {
          setBackendOnline(true);
          setModels(res.models);
          setSelectedModelId(res.active_model || "rule_based");
        }
      } catch {
        if (!cancelled) {
          setBackendOnline(false);
          setModels([
            {
              model_id: "rule_based",
              model_name: "Rule-Based Heuristic (Baseline)",
              framework: "TypeScript (browser)",
              input_type: "single_hand_rules",
              description: "Non-ML fallback baseline using finger-extension rules.",
              dependency_ready: true,
              is_ml: false,
              status: "baseline_ready",
              file_exists: true,
              file_size_kb: 0,
              classes: BASELINE_SUPPORTED_SIGNS,
              num_classes: BASELINE_SUPPORTED_SIGNS.length,
              sequence_length: null,
              sequence_data_source: null,
              trained_at: null,
              metrics: null,
              error: null,
              is_active: true,
            },
          ]);
          setSelectedModelId("rule_based");
        }
      }
    };
    loadModels();
    return () => {
      cancelled = true;
    };
  }, []);

  const selectedModel = models.find((m) => m.model_id === selectedModelId);
  const supportedClasses = selectedModel?.classes || [];

  const handleModelChange = async (value: string) => {
    setSelectedModelId(value);
    seqBufferRef.current.clear();
    setBufferFill(0);
    setCurrentSign("");
    setConfidence(0);
    setTopPreds([]);
    if (backendOnline) {
      try {
        await api.selectModel(value);
      } catch (err) {
        console.warn("Could not persist model selection:", err);
      }
    }
  };

  const appendStableSign = useCallback(
    async (label: string, conf: number) => {
      if (label === lastCandidateRef.current) {
        stableCountRef.current += 1;
      } else {
        lastCandidateRef.current = label;
        stableCountRef.current = 1;
      }

      // Require 2 consecutive consistent predictions before committing text
      if (stableCountRef.current < 2) return;

      setCurrentSign(label);
      setConfidence(conf);

      // Avoid repeatedly adding the exact same consecutive prediction
      if (label === lastAppendedRef.current) return;
      lastAppendedRef.current = label;

      let outputToken = label;
      const lang = languageRef.current;
      if (lang !== "en") {
        try {
          const { data } = await supabase.functions.invoke("translate-text", {
            body: {
              text: label,
              sourceLanguage: "en",
              targetLanguage: lang,
            },
          });
          if (data?.translatedText) {
            outputToken = data.translatedText;
          }
        } catch {
          // Keep English token if translation service is unavailable
        }
      }

      setDetectedText((prev) => {
        const next = prev ? `${prev} ${outputToken}` : outputToken;
        onDetectedTextChange?.(next);
        return next;
      });
    },
    [onDetectedTextChange]
  );

  const stopDetection = useCallback(() => {
    if (animRef.current) {
      cancelAnimationFrame(animRef.current);
      animRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    handsRef.current = null;
    seqBufferRef.current.clear();
    lastCandidateRef.current = "";
    stableCountRef.current = 0;
    lastAppendedRef.current = "";
    setBufferFill(0);
    setHandCount(0);
    setIsActive(false);
    setCurrentSign("");
    setConfidence(0);
    setTopPreds([]);
    setLatencyMs(null);
  }, []);

  const startDetection = useCallback(async () => {
    setError(null);
    setIsLoading(true);
    seqBufferRef.current.clear();
    lastCandidateRef.current = "";
    stableCountRef.current = 0;
    lastAppendedRef.current = "";

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error(
          "Webcam API (getUserMedia) is unavailable. Open this app on localhost in Chrome or Edge."
        );
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      });

      if (!videoRef.current || !canvasRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        throw new Error("Video canvas is not ready yet.");
      }

      videoRef.current.srcObject = stream;
      streamRef.current = stream;

      await new Promise<void>((resolve, reject) => {
        if (!videoRef.current) return reject(new Error("Missing video element"));
        videoRef.current.onloadedmetadata = () => {
          videoRef.current?.play().then(resolve).catch(reject);
        };
        videoRef.current.onerror = () => reject(new Error("Camera stream failed to load."));
      });

      const vw = videoRef.current.videoWidth || 640;
      const vh = videoRef.current.videoHeight || 480;
      canvasRef.current.width = vw;
      canvasRef.current.height = vh;

      setIsActive(true);
      setIsLoading(false);

      // Load MediaPipe Hands script dynamically from CDN (preserving existing working approach)
      await new Promise<void>((resolve, reject) => {
        if ((window as any).Hands) {
          resolve();
          return;
        }
        const script = document.createElement("script");
        script.src =
          "https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/hands.min.js";
        script.crossOrigin = "anonymous";
        script.onload = () => setTimeout(resolve, 350);
        script.onerror = () => reject(new Error("Failed to load MediaPipe Hands library."));
        document.head.appendChild(script);
      });

      const HandsClass = (window as any).Hands;
      const hands = new HandsClass({
        locateFile: (file: string) =>
          `https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/${file}`,
      });

      // Track up to 2 hands for authentic ISL support
      hands.setOptions({
        maxNumHands: 2,
        modelComplexity: 0,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });

      hands.onResults((results: any) => {
        const canvas = canvasRef.current;
        const video = videoRef.current;
        if (!canvas || !video) return;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;

        // Draw mirrored webcam feed
        ctx.save();
        ctx.scale(-1, 1);
        ctx.drawImage(video, -canvas.width, 0, canvas.width, canvas.height);
        ctx.restore();

        const rawHands: NormalizedLandmark[][] = results.multiHandLandmarks || [];
        const handednessLabels: string[] = (results.multiHandedness || []).map(
          (h: any) => h?.label || ""
        );

        setHandCount(rawHands.length);

        if (rawHands.length === 0) {
          // Handle no-hand-detected condition cleanly
          stableCountRef.current = 0;
          lastCandidateRef.current = "";
          lastAppendedRef.current = "";
          setCurrentSign("");
          setConfidence(0);
          setTopPreds([]);
          return;
        }

        // Draw mirrored hand overlays for all detected hands
        rawHands.forEach((lmList, idx) => {
          const mirrored = lmList.map((lm) => ({ x: 1 - lm.x, y: lm.y, z: lm.z }));
          drawHandOverlay(ctx, mirrored, canvas.width, canvas.height, idx);
        });

        // Push normalized 126-dim feature vector into sequence buffer for 1D-CNN
        const featureVec = packHandsFeatureVector(rawHands, handednessLabels);
        const currentModel = activeModelRef.current;
        if (currentModel === "cnn1d") {
          seqBufferRef.current.push(featureVec);
          setBufferFill(seqBufferRef.current.length);
        }

        const now = Date.now();
        if (now - lastPredTimeRef.current < 550 || inFlightRef.current) return;
        lastPredTimeRef.current = now;

        if (currentModel === "rule_based") {
          const firstHand = rawHands[0].map((lm) => [lm.x, lm.y, lm.z ?? 0]);
          const res = classifyRuleBaseline(firstHand);
          if (res) {
            setTopPreds([{ label: res.label, confidence: res.confidence }]);
            setLatencyMs(null);
            appendStableSign(res.label, res.confidence);
          }
          return;
        }

        // Wait until sequence buffer has enough frames for 1D-CNN
        if (currentModel === "cnn1d" && seqBufferRef.current.length < 5) {
          return;
        }

        inFlightRef.current = true;
        const payload =
          currentModel === "cnn1d"
            ? {
                model_id: "cnn1d",
                sequence: seqBufferRef.current.getSequence(),
              }
            : {
                model_id: currentModel,
                feature_vector: featureVec,
              };

        api
          .predict(payload)
          .then((res) => {
            if (res.detected && res.label) {
              setTopPreds(res.top_predictions || []);
              setLatencyMs(res.latency_ms ?? null);
              appendStableSign(res.label, res.confidence);
            }
          })
          .catch((err) => {
            setError(err instanceof Error ? err.message : "Prediction request failed.");
          })
          .finally(() => {
            inFlightRef.current = false;
          });
      });

      handsRef.current = hands;

      const loop = async () => {
        if (videoRef.current && handsRef.current && streamRef.current?.active) {
          try {
            await handsRef.current.send({ image: videoRef.current });
          } catch (e) {
            console.error("MediaPipe frame error:", e);
          }
          animRef.current = requestAnimationFrame(loop);
        }
      };
      loop();
    } catch (err) {
      setIsLoading(false);
      stopDetection();
      if (err instanceof Error) {
        if (err.name === "NotAllowedError") {
          setError(
            "Webcam permission denied. Allow camera access in browser settings and click Start again."
          );
        } else if (err.name === "NotFoundError") {
          setError("No webcam detected on this device.");
        } else {
          setError(err.message);
        }
      } else {
        setError("Failed to start webcam detection.");
      }
    }
  }, [appendStableSign, stopDetection]);

  useEffect(() => {
    return () => {
      stopDetection();
    };
  }, [stopDetection]);

  const speakCurrentText = () => {
    if (!detectedText.trim() || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(detectedText);
    u.lang = BCP47_MAP[language] || "en-IN";
    u.rate = 0.92;
    window.speechSynthesis.speak(u);
  };

  const clearText = () => {
    setDetectedText("");
    lastAppendedRef.current = "";
    onDetectedTextChange?.("");
  };

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Model Selector Bar */}
      <div className="feature-card flex flex-col md:flex-row md:items-center justify-between gap-4 py-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-primary" />
            <span className="text-sm font-semibold text-foreground">
              Recognition Engine
            </span>
            {selectedModelId === "rule_based" ? (
              <Badge variant="secondary" className="text-[11px]">
                Non-ML Baseline
              </Badge>
            ) : (
              <Badge className="bg-primary/15 text-primary hover:bg-primary/15 border-0 text-[11px]">
                Trained ML Model
              </Badge>
            )}
          </div>
          <p className="text-xs text-muted-foreground">
            {selectedModelId === "rule_based"
              ? "Running browser heuristic rules (preserved baseline). Train an ML model in Model Management for ISL dataset predictions."
              : `Running real-time inference via FastAPI using ${selectedModel?.model_name}.`}
          </p>
        </div>

        <Select value={selectedModelId} onValueChange={handleModelChange}>
          <SelectTrigger className="w-full md:w-[290px] rounded-xl bg-secondary/50 border-primary/20">
            <SelectValue placeholder="Choose model" />
          </SelectTrigger>
          <SelectContent>
            {models.map((m) => {
              const disabled = m.is_ml && m.status !== "trained";
              return (
                <SelectItem key={m.model_id} value={m.model_id} disabled={disabled}>
                  {m.model_name}
                  {disabled ? " (Not trained)" : ""}
                </SelectItem>
              );
            })}
          </SelectContent>
        </Select>
      </div>

      {/* Main Grid */}
      <div className="grid lg:grid-cols-3 gap-6">
        {/* Camera Feed */}
        <div className="lg:col-span-2 feature-card space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-xl bg-primary/10 text-primary">
                <Hand className="h-5 w-5" />
              </div>
              <div>
                <h2 className="font-semibold text-foreground">Webcam &amp; Hand Tracking</h2>
                <p className="text-xs text-muted-foreground">
                  MediaPipe Hands • Up to 2 hands • 21 landmarks/hand
                </p>
              </div>
            </div>
            <StatusIndicator
              status={isActive ? (handCount > 0 ? "active" : "idle") : error ? "error" : "idle"}
              label={
                isActive
                  ? handCount > 0
                    ? `${handCount} hand${handCount > 1 ? "s" : ""} detected`
                    : "No hand detected"
                  : error
                  ? "Error"
                  : "Camera Off"
              }
            />
          </div>

          <div
            className={cn(
              "relative aspect-video rounded-2xl overflow-hidden bg-secondary/70 border-2 border-border",
              isActive && "border-primary/40",
              handCount > 0 && "border-primary"
            )}
          >
            {/* Properly hidden source video element (fixes original overlap bug) */}
            <video ref={videoRef} autoPlay playsInline muted className="hidden" aria-hidden="true" />

            <canvas
              ref={canvasRef}
              className={cn("w-full h-full object-contain", !isActive && "hidden")}
              aria-label="Live webcam feed with MediaPipe hand landmarks"
            />

            {!isActive && (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 p-6 text-center">
                <div className="p-4 rounded-2xl bg-background border border-border shadow-sm">
                  {isLoading ? (
                    <Loader2 className="h-10 w-10 text-primary animate-spin" />
                  ) : (
                    <CameraOff className="h-10 w-10 text-primary/70" />
                  )}
                </div>
                {error ? (
                  <p className="text-sm text-destructive max-w-md font-medium" role="alert">
                    {error}
                  </p>
                ) : (
                  <p className="text-sm text-muted-foreground max-w-sm">
                    Click <strong>Start</strong> to enable your webcam and detect hand
                    landmarks in real time.
                  </p>
                )}
              </div>
            )}

            {isActive && (
              <>
                <div className="absolute top-3 left-3 flex items-center gap-2 px-3 py-1 rounded-full bg-destructive text-destructive-foreground text-xs font-semibold shadow-sm">
                  <span className="h-2 w-2 rounded-full bg-destructive-foreground animate-pulse" />
                  LIVE
                </div>

                {currentSign && (
                  <div className="absolute top-3 right-3 px-4 py-2 rounded-xl bg-primary text-primary-foreground shadow-md animate-scale-in">
                    <span className="text-lg font-bold">{currentSign}</span>
                    <span className="ml-2 text-xs opacity-90">
                      {Math.round(confidence * 100)}%
                    </span>
                  </div>
                )}

                {handCount === 0 && (
                  <div className="absolute bottom-3 left-1/2 -translate-x-1/2 px-3.5 py-1.5 rounded-full bg-background/90 border border-border text-xs font-medium text-muted-foreground shadow-sm">
                    Place one or both hands clearly in front of the camera
                  </div>
                )}
              </>
            )}
          </div>

          {selectedModelId === "cnn1d" && isActive && (
            <div className="space-y-1.5">
              <div className="flex justify-between text-xs text-muted-foreground">
                <span>Dynamic Frame Sequence Buffer (1D-CNN)</span>
                <span>
                  {bufferFill} / {DEFAULT_SEQUENCE_LENGTH} frames
                </span>
              </div>
              <div className="h-2 rounded-full bg-secondary overflow-hidden">
                <div
                  className="h-full bg-primary transition-all duration-150"
                  style={{
                    width: `${Math.min(100, (bufferFill / DEFAULT_SEQUENCE_LENGTH) * 100)}%`,
                  }}
                />
              </div>
            </div>
          )}

          {/* Controls */}
          <div className="flex flex-wrap gap-3 justify-center pt-1">
            <Button
              size="lg"
              variant={isActive ? "destructive" : "default"}
              onClick={isActive ? stopDetection : startDetection}
              disabled={isLoading}
              className="min-w-[140px] gap-2 rounded-xl"
            >
              {isLoading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Starting...
                </>
              ) : isActive ? (
                <>
                  <CameraOff className="h-4 w-4" />
                  Stop
                </>
              ) : (
                <>
                  <Camera className="h-4 w-4" />
                  Start
                </>
              )}
            </Button>

            <Button
              size="lg"
              variant="outline"
              onClick={speakCurrentText}
              disabled={!detectedText.trim()}
              className="min-w-[120px] gap-2 rounded-xl border-primary/30 hover:bg-primary/10"
            >
              <Volume2 className="h-4 w-4 text-primary" />
              Speak
            </Button>

            <Button
              size="lg"
              variant="ghost"
              onClick={clearText}
              disabled={!detectedText}
              className="gap-2 rounded-xl text-muted-foreground hover:text-destructive"
            >
              <Trash2 className="h-4 w-4" />
              Clear
            </Button>
          </div>
        </div>

        {/* Side Prediction & Output Panel */}
        <div className="space-y-4">
          <div className="feature-card space-y-3">
            <h3 className="text-sm font-semibold text-foreground">Current Prediction</h3>
            <div className="p-4 rounded-xl bg-secondary/70 border border-primary/15 text-center min-h-[110px] flex flex-col items-center justify-center">
              {currentSign ? (
                <>
                  <span className="text-3xl font-extrabold text-primary">{currentSign}</span>
                  <span className="text-xs text-muted-foreground mt-1">
                    {selectedModelId === "rule_based" ? "Heuristic score" : "Confidence"}:{" "}
                    <strong>{(confidence * 100).toFixed(1)}%</strong>
                    {latencyMs !== null ? ` • ${latencyMs} ms` : ""}
                  </span>
                </>
              ) : (
                <span className="text-sm text-muted-foreground">
                  {isActive ? "Waiting for stable hand sign..." : "Camera is inactive"}
                </span>
              )}
            </div>

            {topPreds.length > 1 && (
              <div className="space-y-1.5 pt-1">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
                  Top Predictions
                </p>
                {topPreds.map((p) => (
                  <div key={p.label} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="font-medium text-foreground">{p.label}</span>
                      <span className="text-muted-foreground">
                        {(p.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-1.5 rounded-full bg-secondary overflow-hidden">
                      <div
                        className="h-full bg-primary/80 rounded-full"
                        style={{ width: `${Math.round(p.confidence * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="feature-card space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-foreground">Recognized Text</h3>
              <TextToSpeechButton text={detectedText} language={language} />
            </div>
            <div
              className="min-h-[110px] p-3.5 rounded-xl bg-secondary/50 border border-border text-sm text-foreground leading-relaxed"
              aria-live="polite"
            >
              {detectedText || (
                <span className="text-muted-foreground italic">
                  Recognized signs appear here without rapid duplicates...
                </span>
              )}
            </div>
            <p className="text-[11px] text-muted-foreground">
              Note: Displays isolated sign tokens supported by the selected model — not full
              grammatical sentence translation.
            </p>
          </div>

          <div className="feature-card space-y-2.5">
            <h3 className="text-sm font-semibold text-foreground">
              Supported Classes ({supportedClasses.length})
            </h3>
            <div className="flex flex-wrap gap-1.5 max-h-32 overflow-y-auto">
              {supportedClasses.length > 0 ? (
                supportedClasses.map((cls) => (
                  <Badge
                    key={cls}
                    variant="secondary"
                    className="bg-primary/10 text-primary hover:bg-primary/10 font-medium text-xs"
                  >
                    {cls}
                  </Badge>
                ))
              ) : (
                <span className="text-xs text-muted-foreground">None loaded</span>
              )}
            </div>
          </div>

          {selectedModelId === "rule_based" && (
            <div className="p-3.5 rounded-xl bg-warning/10 border border-warning/25 flex items-start gap-2.5 text-xs text-muted-foreground">
              <AlertTriangle className="h-4 w-4 text-warning shrink-0 mt-0.5" />
              <span>
                Rule-based mode is a non-ML heuristic baseline. Download an ISL dataset and
                train SVM, MLP, or 1D-CNN for genuine machine learning predictions.
              </span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
