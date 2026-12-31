import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Camera,
  Volume2,
  BarChart3,
  Database,
  Cpu,
  Info,
  Hand,
  ArrowRight,
  AlertCircle,
  CheckCircle2,
  Clock,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import {
  api,
  DatasetStatusResponse,
  EvaluationResponse,
  ModelsResponse,
} from "@/lib/api";

export function DashboardPage() {
  const [dataset, setDataset] = useState<DatasetStatusResponse | null>(null);
  const [evaluation, setEvaluation] = useState<EvaluationResponse | null>(null);
  const [modelsData, setModelsData] = useState<ModelsResponse | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const [ds, ev, md] = await Promise.all([
          api.getDatasetStatus(false),
          api.getEvaluation(),
          api.getModels(),
        ]);
        if (!cancelled) {
          setDataset(ds);
          setEvaluation(ev);
          setModelsData(md);
          setBackendError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setBackendError(
            err instanceof Error
              ? err.message
              : "Could not reach the FastAPI backend on port 8000."
          );
        }
      }
    };
    load();
    return () => {
      cancelled = true;
    };
  }, []);

  const trainedMlCount =
    modelsData?.models.filter((m) => m.is_ml && m.status === "trained").length ?? 0;

  const quickLinks = [
    {
      to: "/detect",
      title: "Live Sign Detection",
      desc: "Real-time webcam tracking with MediaPipe (up to 2 hands) and ML prediction.",
      icon: Camera,
    },
    {
      to: "/tts",
      title: "Text to Speech",
      desc: "Speak detected signs aloud with voice, rate, pitch, and repeat controls.",
      icon: Volume2,
    },
    {
      to: "/comparison",
      title: "Model Comparison",
      desc: "Compare SVM, MLP, and 1D-CNN using genuine held-out test metrics.",
      icon: BarChart3,
    },
    {
      to: "/dataset",
      title: "Dataset Information",
      desc: "Verified ISL sources, licenses, sample counts, and preprocessing status.",
      icon: Database,
    },
    {
      to: "/models",
      title: "Model Management",
      desc: "Inspect model files, trigger training, and select the active classifier.",
      icon: Cpu,
    },
    {
      to: "/about",
      title: "About Project",
      desc: "Problem statement, methodology, architecture, and future enhancements.",
      icon: Info,
    },
  ];

  const datasetLabel =
    dataset?.readiness === "ready_to_train"
      ? "Ready to Train"
      : dataset?.readiness === "needs_preprocessing"
      ? "Needs Preprocessing"
      : dataset?.readiness === "processed_only"
      ? "Processed Data Ready"
      : "Pending Download";

  return (
    <div className="space-y-8 animate-fade-in">
      {/* Hero Banner */}
      <section className="lavender-panel p-6 sm:p-10 relative overflow-hidden">
        <div className="max-w-3xl space-y-5 relative z-10">
          <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-background/90 border border-primary/20 text-primary text-xs font-semibold shadow-sm">
            <Hand className="h-3.5 w-3.5" />
            Indian Sign Language (ISL) Assistive AI Platform
          </div>
          <h2 className="text-3xl sm:text-4xl lg:text-[2.6rem] font-extrabold text-foreground leading-tight">
            Real-Time Sign Language to{" "}
            <span className="gradient-text">Voice Translation</span>
          </h2>
          <p className="text-base sm:text-lg text-muted-foreground leading-relaxed max-w-2xl">
            Bridge communication gaps for people with hearing and speech impairments
            using real-time MediaPipe hand landmark tracking, three lightweight machine
            learning models (SVM, MLP, 1D-CNN), multilingual text output, and natural
            browser speech synthesis.
          </p>
          <div className="flex flex-wrap gap-3 pt-1">
            <Button asChild size="lg" className="gap-2 rounded-xl shadow-sm">
              <Link to="/detect">
                <Camera className="h-5 w-5" />
                Start Recognition
                <ArrowRight className="h-4 w-4" />
              </Link>
            </Button>
            <Button
              asChild
              variant="outline"
              size="lg"
              className="gap-2 rounded-xl bg-background/90 border-primary/25 hover:bg-background"
            >
              <Link to="/dataset">
                <Database className="h-5 w-5 text-primary" />
                Dataset Setup
              </Link>
            </Button>
          </div>
        </div>
      </section>

      {/* Backend connection banner if offline */}
      {backendError && (
        <div
          className="flex items-start gap-3 p-4 rounded-2xl bg-warning/10 border border-warning/30 text-sm"
          role="alert"
        >
          <AlertCircle className="h-5 w-5 text-warning shrink-0 mt-0.5" />
          <div className="space-y-1">
            <p className="font-semibold text-foreground">
              Python ML Backend Offline (Browser Rule Baseline Still Works)
            </p>
            <p className="text-muted-foreground">
              Start the FastAPI backend to inspect datasets, train SVM/MLP/1D-CNN models,
              and run ML inference:{" "}
              <code className="px-1.5 py-0.5 rounded bg-background border border-border text-xs">
                uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
              </code>
            </p>
          </div>
        </div>
      )}

      {/* Status Summary Cards */}
      <section className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="feature-card space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              Dataset Status
            </span>
            <Database className="h-4 w-4 text-primary" />
          </div>
          <p className="text-xl font-bold text-foreground">
            {backendError ? "Backend Offline" : datasetLabel}
          </p>
          <p className="text-xs text-muted-foreground">
            {dataset?.raw.raw_available
              ? `${dataset.raw.total_samples} sample(s) in ${dataset.raw.total_classes} class(es)`
              : "No raw ISL dataset placed in data/raw/ yet"}
          </p>
        </div>

        <div className="feature-card space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              Trained ML Models
            </span>
            <Cpu className="h-4 w-4 text-primary" />
          </div>
          <p className="text-xl font-bold text-foreground">
            {backendError ? "— / 3" : `${trainedMlCount} / 3`}
          </p>
          <p className="text-xs text-muted-foreground">
            SVM, MLP, and 1D-CNN (+ Rule Baseline preserved)
          </p>
        </div>

        <div className="feature-card space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              Best Model
            </span>
            <BarChart3 className="h-4 w-4 text-primary" />
          </div>
          <p className="text-xl font-bold text-foreground uppercase">
            {evaluation?.best_model ? evaluation.best_model : "Pending"}
          </p>
          <p className="text-xs text-muted-foreground">
            {evaluation?.best_model
              ? "Based on actual held-out test F1-score"
              : "Train models on a dataset to compare"}
          </p>
        </div>

        <div className="feature-card space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              Active Classifier
            </span>
            <Hand className="h-4 w-4 text-primary" />
          </div>
          <p className="text-xl font-bold text-foreground">
            {modelsData?.active_model
              ? modelsData.active_model === "rule_based"
                ? "Rule Baseline"
                : modelsData.active_model.toUpperCase()
              : "Rule Baseline"}
          </p>
          <p className="text-xs text-muted-foreground">
            {modelsData?.active_model && modelsData.active_model !== "rule_based"
              ? "ML inference via FastAPI"
              : "Non-ML heuristic fallback"}
          </p>
        </div>
      </section>

      {/* Model Comparison Summary */}
      <section className="feature-card space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-lg font-semibold text-foreground">
              Model Comparison Summary
            </h3>
            <p className="text-sm text-muted-foreground">
              Real held-out test metrics only — no fabricated accuracy values
            </p>
          </div>
          <Button asChild variant="outline" size="sm" className="gap-1.5">
            <Link to="/comparison">
              Full Comparison
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </Button>
        </div>

        <div className="grid md:grid-cols-3 gap-4">
          {[
            { id: "svm", name: "SVM (RBF Kernel)", type: "scikit-learn • Static" },
            { id: "mlp", name: "MLP Neural Network", type: "scikit-learn • Static" },
            { id: "cnn1d", name: "1D-CNN Sequence", type: "TensorFlow/Keras • Dynamic" },
          ].map((item) => {
            const entry = evaluation?.models?.[item.id];
            const isTrained = entry?.status === "trained" && entry.metrics;
            return (
              <div
                key={item.id}
                className="p-4 rounded-xl bg-secondary/50 border border-border/80 space-y-2"
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-foreground text-sm">{item.name}</span>
                  {isTrained ? (
                    <Badge className="bg-success/15 text-success hover:bg-success/15 border-0 gap-1">
                      <CheckCircle2 className="h-3 w-3" /> Trained
                    </Badge>
                  ) : (
                    <Badge variant="secondary" className="gap-1 text-muted-foreground">
                      <Clock className="h-3 w-3" /> Pending
                    </Badge>
                  )}
                </div>
                <p className="text-xs text-muted-foreground">{item.type}</p>
                {isTrained && entry.metrics ? (
                  <div className="pt-2 grid grid-cols-2 gap-2 text-xs">
                    <div>
                      <span className="text-muted-foreground">Accuracy:</span>{" "}
                      <strong className="text-foreground">
                        {(entry.metrics.accuracy * 100).toFixed(2)}%
                      </strong>
                    </div>
                    <div>
                      <span className="text-muted-foreground">F1-Score:</span>{" "}
                      <strong className="text-foreground">
                        {(entry.metrics.f1_score * 100).toFixed(2)}%
                      </strong>
                    </div>
                  </div>
                ) : (
                  <p className="pt-2 text-xs text-muted-foreground italic">
                    Awaiting ISL dataset &amp; training run
                  </p>
                )}
              </div>
            );
          })}
        </div>
      </section>

      {/* Quick Navigation Grid */}
      <section className="space-y-4">
        <h3 className="text-lg font-semibold text-foreground">Quick Navigation</h3>
        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {quickLinks.map(({ to, title, desc, icon: Icon }) => (
            <Link
              key={to}
              to={to}
              className="feature-card group flex flex-col gap-3 hover:-translate-y-0.5"
            >
              <div className="w-11 h-11 rounded-xl bg-primary/10 text-primary flex items-center justify-center group-hover:bg-primary group-hover:text-primary-foreground transition-colors">
                <Icon className="h-5 w-5" />
              </div>
              <div>
                <h4 className="font-semibold text-foreground flex items-center justify-between">
                  {title}
                  <ArrowRight className="h-4 w-4 text-muted-foreground group-hover:text-primary group-hover:translate-x-0.5 transition-all" />
                </h4>
                <p className="text-sm text-muted-foreground mt-1">{desc}</p>
              </div>
            </Link>
          ))}
        </div>
      </section>
    </div>
  );
}
