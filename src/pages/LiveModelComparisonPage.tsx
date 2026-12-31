import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  CameraOff,
  CheckCircle2,
  Clock,
  Cpu,
  GitCompare,
  Loader2,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Square,
  Trash2,
  XCircle,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { StatusIndicator } from "@/components/StatusIndicator";
import { TextToSpeechButton } from "@/components/TextToSpeechButton";
import { cn } from "@/lib/utils";
import {
  api,
  LiveComparisonModelPrediction,
  LiveComparisonModelStatus,
  LiveComparisonPredictResponse,
  LiveComparisonStatusResponse,
} from "@/lib/api";

interface LiveModelComparisonPageProps {
  language: string;
}

interface HistoryEntry {
  frameNumber: number;
  svmPrediction: string;
  cnnPrediction: string;
  agreementStatus: LiveComparisonPredictResponse["agreement_status"];
  svmMs: number | null;
  cnnMs: number | null;
  totalMs: number;
}

const MAX_HISTORY_ROWS = 30;
const DEFAULT_INTERVAL_MS = 500;

function formatConfidence(pred: LiveComparisonModelPrediction | null): string {
  if (!pred || pred.confidence === null || pred.confidence === undefined) {
    return "Not available";
  }
  if (pred.confidence_type === "decision_score") {
    return `Decision score: ${pred.confidence.toFixed(4)}`;
  }
  return `${(pred.confidence * 100).toFixed(1)}%`;
}

function modelBadgeProps(status: string): {
  label: string;
  className: string;
} {
  if (status === "ready") {
    return {
      label: "Loaded",
      className: "bg-success/15 text-success border-0",
    };
  }
  if (status === "error") {
    return {
      label: "Load Error",
      className: "bg-destructive/15 text-destructive border-0",
    };
  }
  if (status === "unavailable") {
    return {
      label: "Unavailable",
      className: "bg-warning/15 text-warning border-0",
    };
  }
  return {
    label: "Checking",
    className: "bg-secondary text-muted-foreground border-0",
  };
}

function ModelPredictionCard({
  title,
  subtitle,
  modelStatus,
  prediction,
  onAppend,
  preprocessingSummary,
  accentClass,
}: {
  title: string;
  subtitle: string;
  modelStatus: LiveComparisonModelStatus | null;
  prediction: LiveComparisonModelPrediction | null;
  onAppend: (label: string) => void;
  preprocessingSummary: string;
  accentClass: string;
}) {
  const effectiveStatus = prediction?.status ?? modelStatus?.status ?? "not_loaded";
  const badge = modelBadgeProps(effectiveStatus);
  const errorMsg = prediction?.error ?? modelStatus?.error ?? null;

  return (
    <div className="feature-card space-y-4 flex flex-col">
      <div className="flex items-start justify-between gap-2">
        <div className="space-y-0.5">
          <h3 className="text-base font-bold text-foreground">{title}</h3>
          <p className="text-xs text-muted-foreground">{subtitle}</p>
        </div>
        <Badge className={cn("text-[11px] shrink-0", badge.className)}>
          {badge.label}
        </Badge>
      </div>

      <div
        className={cn(
          "rounded-xl border p-4 text-center min-h-[116px] flex flex-col items-center justify-center gap-1",
          effectiveStatus === "ready"
            ? accentClass
            : "bg-secondary/50 border-border"
        )}
      >
        {prediction?.predicted_class ? (
          <>
            <span className="text-3xl font-extrabold text-foreground tracking-tight">
              {prediction.predicted_class}
            </span>
            <span className="text-xs text-muted-foreground">
              {prediction.confidence_type === "decision_score"
                ? formatConfidence(prediction)
                : prediction.confidence !== null
                ? `Est. model probability: ${formatConfidence(prediction)}`
                : "Est. model probability: Not available"}
            </span>
          </>
        ) : effectiveStatus === "unavailable" || effectiveStatus === "error" ? (
          <span className="text-sm font-medium text-warning">
            Model unavailable
          </span>
        ) : (
          <span className="text-sm text-muted-foreground">
            Waiting for prediction...
          </span>
        )}
      </div>

      <div className="grid grid-cols-2 gap-2 text-xs">
        <div className="rounded-lg bg-secondary/50 p-2.5">
          <p className="text-muted-foreground">Inference Time</p>
          <p className="font-semibold text-foreground mt-0.5">
            {prediction?.prediction_time_ms !== null &&
            prediction?.prediction_time_ms !== undefined
              ? `${prediction.prediction_time_ms.toFixed(2)} ms`
              : "—"}
          </p>
        </div>
        <div className="rounded-lg bg-secondary/50 p-2.5">
          <p className="text-muted-foreground">Classes Loaded</p>
          <p className="font-semibold text-foreground mt-0.5">
            {modelStatus?.loaded ? modelStatus.num_classes : "—"}
          </p>
        </div>
      </div>

      <p className="text-[11px] text-muted-foreground leading-relaxed">
        <strong>Preprocessing:</strong> {preprocessingSummary}
      </p>

      {errorMsg && (
        <div className="rounded-lg bg-warning/10 border border-warning/25 p-2.5 text-[11px] text-muted-foreground flex items-start gap-2">
          <AlertTriangle className="h-3.5 w-3.5 text-warning shrink-0 mt-0.5" />
          <span className="break-all">{errorMsg}</span>
        </div>
      )}

      {prediction?.top_predictions && prediction.top_predictions.length > 1 && (
        <div className="space-y-1.5">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
            Top Candidates
          </p>
          {prediction.top_predictions.map((item) => (
            <div key={item.label} className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="font-medium text-foreground">{item.label}</span>
                <span className="text-muted-foreground">
                  {(item.confidence * 100).toFixed(1)}%
                </span>
              </div>
              <div className="h-1.5 rounded-full bg-secondary overflow-hidden">
                <div
                  className="h-full bg-primary/80 rounded-full"
                  style={{ width: `${Math.round(item.confidence * 100)}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      )}

      {prediction?.predicted_class && (
        <Button
          size="sm"
          variant="outline"
          className="mt-auto w-full gap-1.5 rounded-xl"
          onClick={() => onAppend(prediction.predicted_class!)}
        >
          <Plus className="h-3.5 w-3.5" />
          Add &ldquo;{prediction.predicted_class}&rdquo; to Text Output
        </Button>
      )}
    </div>
  );
}

export function LiveModelComparisonPage({ language }: LiveModelComparisonPageProps) {
  const [modelStatus, setModelStatus] = useState<LiveComparisonStatusResponse | null>(null);
  const [statusLoading, setStatusLoading] = useState(true);
  const [backendError, setBackendError] = useState<string | null>(null);

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraLoading, setCameraLoading] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const [detectionState, setDetectionState] = useState<
    "stopped" | "running" | "paused"
  >("stopped");
  const [intervalMs, setIntervalMs] = useState<number>(DEFAULT_INTERVAL_MS);
  const [requestError, setRequestError] = useState<string | null>(null);

  const [latestResult, setLatestResult] =
    useState<LiveComparisonPredictResponse | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [validComparedFrames, setValidComparedFrames] = useState(0);
  const [agreedFrames, setAgreedFrames] = useState(0);
  const [recognizedText, setRecognizedText] = useState("");

  const videoRef = useRef<HTMLVideoElement>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const inFlightRef = useRef<boolean>(false);
  const abortRef = useRef<AbortController | null>(null);
  const frameCounterRef = useRef<number>(0);

  const fetchModelStatus = useCallback(async (forceReload = false) => {
    setStatusLoading(true);
    setBackendError(null);
    try {
      const res = forceReload
        ? await api.loadLiveComparisonModels()
        : await api.getLiveComparisonStatus(true);
      setModelStatus(res);
    } catch (err) {
      setBackendError(
        err instanceof Error
          ? err.message
          : "Could not reach FastAPI backend for live model comparison."
      );
      setModelStatus(null);
    } finally {
      setStatusLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchModelStatus(false);
  }, [fetchModelStatus]);

  const stopTimerAndRequests = useCallback(() => {
    if (timerRef.current !== null) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    inFlightRef.current = false;
  }, []);

  const stopCamera = useCallback(() => {
    stopTimerAndRequests();
    setDetectionState("stopped");
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
  }, [stopTimerAndRequests]);

  const startCamera = useCallback(async () => {
    setCameraError(null);
    setRequestError(null);
    setCameraLoading(true);

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error(
          "Webcam API (getUserMedia) is unavailable. Open this app on localhost in Chrome or Edge."
        );
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      });

      if (!videoRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        throw new Error("Video element is not ready yet.");
      }

      videoRef.current.srcObject = stream;
      streamRef.current = stream;

      await new Promise<void>((resolve, reject) => {
        if (!videoRef.current) return reject(new Error("Missing video element."));
        videoRef.current.onloadedmetadata = () => {
          videoRef.current?.play().then(resolve).catch(reject);
        };
        videoRef.current.onerror = () =>
          reject(new Error("Failed to load webcam stream."));
      });

      setCameraActive(true);
    } catch (err) {
      stopCamera();
      if (err instanceof Error) {
        if (err.name === "NotAllowedError") {
          setCameraError(
            "Camera permission denied. Allow webcam access in your browser settings and try again."
          );
        } else if (err.name === "NotFoundError") {
          setCameraError("No webcam detected on this device.");
        } else {
          setCameraError(err.message);
        }
      } else {
        setCameraError("Failed to start webcam.");
      }
    } finally {
      setCameraLoading(false);
    }
  }, [stopCamera]);

  const captureAndPredict = useCallback(async () => {
    if (inFlightRef.current) return;
    const video = videoRef.current;
    const canvas = captureCanvasRef.current;
    if (!video || !canvas || !streamRef.current?.active || video.readyState < 2) {
      return;
    }

    const width = video.videoWidth || 640;
    const height = video.videoHeight || 480;
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // Capture the EXACT same raw frame once (no mirroring distortion) for both models
    ctx.drawImage(video, 0, 0, width, height);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.85);

    const controller = new AbortController();
    abortRef.current = controller;
    inFlightRef.current = true;

    try {
      const res = await api.predictLiveComparison(dataUrl, controller.signal);
      if (controller.signal.aborted) return;

      frameCounterRef.current += 1;
      const frameNum = frameCounterRef.current;
      setLatestResult(res);
      setRequestError(null);

      if (res.agreement !== null) {
        setValidComparedFrames((prev) => prev + 1);
        if (res.agreement) {
          setAgreedFrames((prev) => prev + 1);
        }
      }

      setHistory((prev) => {
        const entry: HistoryEntry = {
          frameNumber: frameNum,
          svmPrediction: res.svm.predicted_class ?? "Unavailable",
          cnnPrediction: res.cnn.predicted_class ?? "Unavailable",
          agreementStatus: res.agreement_status,
          svmMs: res.svm.prediction_time_ms,
          cnnMs: res.cnn.prediction_time_ms,
          totalMs: res.total_prediction_time_ms,
        };
        return [entry, ...prev].slice(0, MAX_HISTORY_ROWS);
      });
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        return;
      }
      setRequestError(
        err instanceof Error ? err.message : "Live comparison request failed."
      );
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      inFlightRef.current = false;
    }
  }, []);

  useEffect(() => {
    if (detectionState === "running" && cameraActive) {
      captureAndPredict();
      timerRef.current = setInterval(() => {
        captureAndPredict();
      }, intervalMs);
      return () => {
        stopTimerAndRequests();
      };
    }
    stopTimerAndRequests();
    return undefined;
  }, [detectionState, cameraActive, intervalMs, captureAndPredict, stopTimerAndRequests]);

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  const handleStartDetection = () => {
    if (!cameraActive) return;
    setRequestError(null);
    setDetectionState("running");
  };

  const handlePauseDetection = () => {
    setDetectionState("paused");
  };

  const handleResumeDetection = () => {
    if (!cameraActive) return;
    setDetectionState("running");
  };

  const handleStopDetection = () => {
    stopTimerAndRequests();
    setDetectionState("stopped");
  };

  const handleClearHistory = () => {
    setHistory([]);
    setValidComparedFrames(0);
    setAgreedFrames(0);
    frameCounterRef.current = 0;
  };

  const appendToText = (label: string) => {
    setRecognizedText((prev) => (prev ? `${prev} ${label}` : label));
  };

  const agreementRatePct =
    validComparedFrames > 0
      ? ((agreedFrames / validComparedFrames) * 100).toFixed(1)
      : null;

  const currentAgreementStatus = (() => {
    if (latestResult) return latestResult.agreement_status;
    if (modelStatus && !modelStatus.svm.loaded && !modelStatus.cnn.loaded) {
      return "both_unavailable" as const;
    }
    if (modelStatus && (!modelStatus.svm.loaded || !modelStatus.cnn.loaded)) {
      return "one_unavailable" as const;
    }
    return "waiting" as const;
  })();

  const agreementView = {
    agree: {
      icon: CheckCircle2,
      title: "Both models agree",
      detail: `SVM: ${latestResult?.svm.predicted_class ?? "—"}  |  2D-CNN: ${
        latestResult?.cnn.predicted_class ?? "—"
      }`,
      className: "bg-success/10 border-success/30 text-success",
    },
    disagree: {
      icon: XCircle,
      title: "Models disagree",
      detail: `SVM: ${latestResult?.svm.predicted_class ?? "—"}  |  2D-CNN: ${
        latestResult?.cnn.predicted_class ?? "—"
      }`,
      className: "bg-destructive/10 border-destructive/30 text-destructive",
    },
    one_unavailable: {
      icon: AlertTriangle,
      title: "One model unavailable",
      detail: !modelStatus?.svm.loaded
        ? "HOG + SVM model artifact is unavailable."
        : "2D-CNN model artifact is unavailable.",
      className: "bg-warning/10 border-warning/30 text-warning",
    },
    both_unavailable: {
      icon: AlertTriangle,
      title: "Both models unavailable",
      detail:
        "No trained HOG + SVM or 2D-CNN model artifacts were found in models/experiments/. Predictions cannot be generated until real trained model files exist.",
      className: "bg-warning/10 border-warning/30 text-warning",
    },
    waiting: {
      icon: GitCompare,
      title: "Waiting for prediction",
      detail: "Start the camera and click Start Detection to compare live predictions.",
      className: "bg-secondary/60 border-border text-muted-foreground",
    },
  }[currentAgreementStatus];

  const AgreementIcon = agreementView.icon;

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Model Availability Banner */}
      <div className="feature-card space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Cpu className="h-5 w-5 text-primary shrink-0" />
            <div>
              <h2 className="text-sm font-semibold text-foreground">
                Live Model Status (Same Frame → Independent Preprocessing)
              </h2>
              <p className="text-xs text-muted-foreground">
                Static single-image sign classification comparing HOG + SVM vs 2D-CNN.
                Models are loaded once in FastAPI and reused across frames.
              </p>
            </div>
          </div>
          <Button
            variant="outline"
            size="sm"
            onClick={() => fetchModelStatus(true)}
            disabled={statusLoading}
            className="gap-2 rounded-xl shrink-0"
          >
            <RefreshCw className={cn("h-3.5 w-3.5", statusLoading && "animate-spin")} />
            Reload Models
          </Button>
        </div>

        {backendError && (
          <div
            className="rounded-xl bg-destructive/10 border border-destructive/25 p-3 text-xs text-destructive flex items-start gap-2"
            role="alert"
          >
            <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
            <span>{backendError}</span>
          </div>
        )}

        {modelStatus && (
          <div className="grid md:grid-cols-2 gap-3 text-xs">
            <div className="rounded-xl bg-secondary/40 border border-border p-3 space-y-1">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-foreground">HOG + SVM</span>
                <Badge className={modelBadgeProps(modelStatus.svm.status).className}>
                  {modelBadgeProps(modelStatus.svm.status).label}
                </Badge>
              </div>
              <p className="text-muted-foreground break-all font-mono text-[11px]">
                {modelStatus.svm.model_path}
              </p>
            </div>
            <div className="rounded-xl bg-secondary/40 border border-border p-3 space-y-1">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-foreground">2D-CNN</span>
                <Badge className={modelBadgeProps(modelStatus.cnn.status).className}>
                  {modelBadgeProps(modelStatus.cnn.status).label}
                </Badge>
              </div>
              <p className="text-muted-foreground break-all font-mono text-[11px]">
                {modelStatus.cnn.model_path}
              </p>
            </div>
          </div>
        )}
      </div>

      {/* Main Layout */}
      <div className="grid lg:grid-cols-3 gap-6">
        {/* Camera Section */}
        <div className="lg:col-span-2 feature-card space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-xl bg-primary/10 text-primary">
                <Camera className="h-5 w-5" />
              </div>
              <div>
                <h2 className="font-semibold text-foreground">Live Camera Feed</h2>
                <p className="text-xs text-muted-foreground">
                  One captured frame sent to both models per interval (no overlap)
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <StatusIndicator
                status={
                  cameraActive ? "active" : cameraError ? "error" : "idle"
                }
                label={
                  cameraActive
                    ? "Camera On"
                    : cameraError
                    ? "Camera Error"
                    : "Camera Off"
                }
              />
              <Badge variant="outline" className="text-[11px] capitalize">
                Detection: {detectionState}
              </Badge>
            </div>
          </div>

          <div
            className={cn(
              "relative aspect-video rounded-2xl overflow-hidden bg-secondary/70 border-2 border-border",
              cameraActive && "border-primary/40",
              detectionState === "running" && "border-primary"
            )}
          >
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className={cn(
                "w-full h-full object-contain",
                !cameraActive && "hidden"
              )}
              aria-label="Live webcam feed for side-by-side model comparison"
            />
            <canvas ref={captureCanvasRef} className="hidden" aria-hidden="true" />

            {!cameraActive && (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 p-6 text-center">
                <div className="p-4 rounded-2xl bg-background border border-border shadow-sm">
                  {cameraLoading ? (
                    <Loader2 className="h-10 w-10 text-primary animate-spin" />
                  ) : (
                    <CameraOff className="h-10 w-10 text-primary/70" />
                  )}
                </div>
                {cameraError ? (
                  <p className="text-sm text-destructive max-w-md font-medium" role="alert">
                    {cameraError}
                  </p>
                ) : (
                  <p className="text-sm text-muted-foreground max-w-sm">
                    Click <strong>Start Camera</strong> to enable your webcam and capture
                    frames for side-by-side HOG + SVM vs 2D-CNN prediction.
                  </p>
                )}
              </div>
            )}

            {cameraActive && detectionState === "running" && (
              <div className="absolute top-3 left-3 flex items-center gap-2 px-3 py-1 rounded-full bg-destructive text-destructive-foreground text-xs font-semibold shadow-sm">
                <span className="h-2 w-2 rounded-full bg-destructive-foreground animate-pulse" />
                DETECTING
              </div>
            )}

            {cameraActive && detectionState === "paused" && (
              <div className="absolute top-3 left-3 flex items-center gap-2 px-3 py-1 rounded-full bg-warning text-warning-foreground text-xs font-semibold shadow-sm">
                PAUSED
              </div>
            )}
          </div>

          {requestError && (
            <div
              className="rounded-xl bg-destructive/10 border border-destructive/25 p-3 text-xs text-destructive"
              role="alert"
            >
              {requestError}
            </div>
          )}

          {/* Controls */}
          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <div className="flex flex-wrap gap-2">
              <Button
                variant={cameraActive ? "destructive" : "default"}
                onClick={cameraActive ? stopCamera : startCamera}
                disabled={cameraLoading}
                className="gap-2 rounded-xl"
              >
                {cameraLoading ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : cameraActive ? (
                  <CameraOff className="h-4 w-4" />
                ) : (
                  <Camera className="h-4 w-4" />
                )}
                {cameraActive ? "Stop Camera" : "Start Camera"}
              </Button>

              {detectionState === "stopped" && (
                <Button
                  variant="secondary"
                  onClick={handleStartDetection}
                  disabled={!cameraActive}
                  className="gap-2 rounded-xl"
                >
                  <Play className="h-4 w-4" />
                  Start Detection
                </Button>
              )}

              {detectionState === "running" && (
                <Button
                  variant="secondary"
                  onClick={handlePauseDetection}
                  className="gap-2 rounded-xl"
                >
                  <Pause className="h-4 w-4" />
                  Pause Detection
                </Button>
              )}

              {detectionState === "paused" && (
                <Button
                  variant="secondary"
                  onClick={handleResumeDetection}
                  className="gap-2 rounded-xl"
                >
                  <Play className="h-4 w-4" />
                  Resume Detection
                </Button>
              )}

              {detectionState !== "stopped" && (
                <Button
                  variant="outline"
                  onClick={handleStopDetection}
                  className="gap-2 rounded-xl"
                >
                  <Square className="h-4 w-4" />
                  Stop Detection
                </Button>
              )}
            </div>

            <div className="flex items-center gap-2 text-xs">
              <Clock className="h-3.5 w-3.5 text-muted-foreground" />
              <span className="text-muted-foreground">Interval:</span>
              <Select
                value={String(intervalMs)}
                onValueChange={(val) => setIntervalMs(Number(val))}
              >
                <SelectTrigger className="w-[100px] h-8 rounded-lg text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="300">300 ms</SelectItem>
                  <SelectItem value="500">500 ms</SelectItem>
                  <SelectItem value="700">700 ms</SelectItem>
                  <SelectItem value="1000">1000 ms</SelectItem>
                </SelectContent>
              </Select>
            </div>
          </div>
        </div>

        {/* Agreement & Live Metrics Panel */}
        <div className="space-y-4">
          <div
            className={cn(
              "rounded-2xl border p-4 space-y-2",
              agreementView.className
            )}
          >
            <div className="flex items-center gap-2 font-semibold text-sm">
              <AgreementIcon className="h-4 w-4 shrink-0" />
              <span>{agreementView.title}</span>
            </div>
            <p className="text-xs opacity-90 leading-relaxed">
              {agreementView.detail}
            </p>
          </div>

          <div className="feature-card space-y-3">
            <h3 className="text-sm font-semibold text-foreground">
              Live Performance Measurements
            </h3>
            <div className="grid grid-cols-2 gap-2.5 text-xs">
              <div className="rounded-xl bg-secondary/50 p-3">
                <p className="text-muted-foreground">SVM Time</p>
                <p className="text-base font-bold text-foreground mt-0.5">
                  {latestResult?.svm.prediction_time_ms !== null &&
                  latestResult?.svm.prediction_time_ms !== undefined
                    ? `${latestResult.svm.prediction_time_ms.toFixed(1)} ms`
                    : "—"}
                </p>
              </div>
              <div className="rounded-xl bg-secondary/50 p-3">
                <p className="text-muted-foreground">2D-CNN Time</p>
                <p className="text-base font-bold text-foreground mt-0.5">
                  {latestResult?.cnn.prediction_time_ms !== null &&
                  latestResult?.cnn.prediction_time_ms !== undefined
                    ? `${latestResult.cnn.prediction_time_ms.toFixed(1)} ms`
                    : "—"}
                </p>
              </div>
              <div className="rounded-xl bg-secondary/50 p-3">
                <p className="text-muted-foreground">Total Time</p>
                <p className="text-base font-bold text-foreground mt-0.5">
                  {latestResult
                    ? `${latestResult.total_prediction_time_ms.toFixed(1)} ms`
                    : "—"}
                </p>
              </div>
              <div className="rounded-xl bg-secondary/50 p-3">
                <p className="text-muted-foreground">Live Agreement</p>
                <p className="text-base font-bold text-foreground mt-0.5">
                  {agreementRatePct !== null ? `${agreementRatePct}%` : "—"}
                </p>
              </div>
            </div>
            <p className="text-[11px] text-muted-foreground leading-relaxed">
              Live agreement rate ({agreedFrames}/{validComparedFrames} valid frames)
              measures how often both models predicted the same class. It is{" "}
              <strong>NOT</strong> ground-truth accuracy.
            </p>
          </div>

          <div className="feature-card space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-foreground">
                Recognized Text Output
              </h3>
              <TextToSpeechButton text={recognizedText} language={language} />
            </div>
            <div className="min-h-[72px] rounded-xl bg-secondary/50 border border-border p-3 text-xs text-foreground leading-relaxed">
              {recognizedText || (
                <span className="text-muted-foreground italic">
                  Add a predicted sign from either card to speak it aloud...
                </span>
              )}
            </div>
            {recognizedText && (
              <Button
                variant="ghost"
                size="sm"
                className="gap-1.5 text-muted-foreground hover:text-destructive"
                onClick={() => setRecognizedText("")}
              >
                <Trash2 className="h-3.5 w-3.5" />
                Clear Text
              </Button>
            )}
          </div>
        </div>
      </div>

      {/* Side-by-Side Prediction Cards */}
      <div className="grid md:grid-cols-2 gap-6">
        <ModelPredictionCard
          title="HOG + SVM"
          subtitle="OpenCV HOG features + scikit-learn SVC"
          modelStatus={modelStatus?.svm ?? null}
          prediction={latestResult?.svm ?? null}
          onAppend={appendToText}
          preprocessingSummary="Letterbox pad (gray 128, no auto-rotate) → 64×64 grayscale → HOG (8×8 cell, 2×2 block, stride 8, 9 bins = 1764 dims)"
          accentClass="bg-primary/5 border-primary/25"
        />
        <ModelPredictionCard
          title="2D-CNN"
          subtitle="Lightweight TensorFlow/Keras CNN"
          modelStatus={modelStatus?.cnn ?? null}
          prediction={latestResult?.cnn ?? null}
          onAppend={appendToText}
          preprocessingSummary="Letterbox pad (gray 128, no auto-rotate) → 96×96 RGB → float32 normalized to [0.0, 1.0]"
          accentClass="bg-accent/30 border-primary/25"
        />
      </div>

      {/* Recognition History */}
      <div className="feature-card space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-foreground">
              Recognition History (last {MAX_HISTORY_ROWS} frames)
            </h3>
            <p className="text-xs text-muted-foreground">
              Bounded in-memory history of live frame predictions.
            </p>
          </div>
          <Button
            variant="outline"
            size="sm"
            onClick={handleClearHistory}
            disabled={history.length === 0}
            className="gap-1.5 rounded-xl"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear History
          </Button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-border text-muted-foreground text-left">
                <th className="py-2 pr-3 font-medium">Frame #</th>
                <th className="py-2 pr-3 font-medium">HOG + SVM</th>
                <th className="py-2 pr-3 font-medium">2D-CNN</th>
                <th className="py-2 pr-3 font-medium">Agreement</th>
                <th className="py-2 text-right font-medium">Time (ms)</th>
              </tr>
            </thead>
            <tbody>
              {history.length === 0 ? (
                <tr>
                  <td colSpan={5} className="py-6 text-center text-muted-foreground">
                    No frames processed yet.
                  </td>
                </tr>
              ) : (
                history.map((row) => (
                  <tr
                    key={row.frameNumber}
                    className="border-b border-border/60 last:border-0"
                  >
                    <td className="py-2 pr-3 font-mono text-muted-foreground">
                      #{row.frameNumber}
                    </td>
                    <td className="py-2 pr-3 font-medium text-foreground">
                      {row.svmPrediction}
                    </td>
                    <td className="py-2 pr-3 font-medium text-foreground">
                      {row.cnnPrediction}
                    </td>
                    <td className="py-2 pr-3">
                      {row.agreementStatus === "agree" ? (
                        <Badge className="bg-success/15 text-success border-0 text-[10px]">
                          Agree
                        </Badge>
                      ) : row.agreementStatus === "disagree" ? (
                        <Badge className="bg-destructive/15 text-destructive border-0 text-[10px]">
                          Disagree
                        </Badge>
                      ) : (
                        <Badge className="bg-warning/15 text-warning border-0 text-[10px]">
                          Unavailable
                        </Badge>
                      )}
                    </td>
                    <td className="py-2 text-right font-mono text-muted-foreground">
                      {row.totalMs.toFixed(1)}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Scientific Scope Notice */}
      <div className="rounded-2xl bg-secondary/40 border border-border p-4 text-xs text-muted-foreground leading-relaxed flex items-start gap-2.5">
        <AlertTriangle className="h-4 w-4 text-warning shrink-0 mt-0.5" />
        <p>
          <strong>Academic Scope Notice:</strong> This page performs{" "}
          <strong>static single-image sign classification</strong> of individual sign
          classes — it is not continuous sentence-level sign language translation.
          Historical LOSO evaluation metrics remain read-only on the Model Performance
          Comparison page and are never mixed with live predictions. Confidence scores
          represent model outputs and are distinct from ground-truth accuracy.
        </p>
      </div>
    </div>
  );
}
