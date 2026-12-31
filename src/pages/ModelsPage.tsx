import { useEffect, useState } from "react";
import {
  Cpu,
  CheckCircle2,
  AlertCircle,
  Play,
  Loader2,
  RefreshCw,
  HardDrive,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { api, JobStatusResponse, ModelInfo } from "@/lib/api";

export function ModelsPage() {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [activeModel, setActiveModel] = useState<string>("");
  const [datasetMode, setDatasetMode] = useState<"combined" | "static_only" | "dynamic_only">(
    "combined"
  );
  const [job, setJob] = useState<JobStatusResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const [mRes, jRes] = await Promise.all([
        api.getModels(),
        api.getTrainingStatus(),
      ]);
      setModels(mRes.models);
      setActiveModel(mRes.active_model);
      setJob(jRes);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Could not connect to FastAPI backend."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  useEffect(() => {
    if (job?.status !== "running") return;
    const timer = setInterval(async () => {
      try {
        const jRes = await api.getTrainingStatus();
        setJob(jRes);
        if (jRes.status !== "running") {
          load();
        }
      } catch {
        // ignore transient errors
      }
    }, 2000);
    return () => clearInterval(timer);
  }, [job?.status]);

  const handleSelect = async (modelId: string) => {
    setError(null);
    setNotice(null);
    try {
      const res = await api.selectModel(modelId);
      setActiveModel(res.active_model);
      setNotice(res.message);
      load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not select model.");
    }
  };

  const handleTrain = async (targets: string[]) => {
    setError(null);
    setNotice(null);
    try {
      const res = await api.startTraining({
        models: targets,
        dataset_mode: datasetMode,
        cnn_epochs: 35,
        test_size: 0.2,
      });
      setNotice(res.message);
      const jRes = await api.getTrainingStatus();
      setJob(jRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not start training.");
    }
  };

  return (
    <div className="space-y-6 animate-fade-in">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-foreground">Model Management</h2>
          <p className="text-sm text-muted-foreground">
            Train SVM, MLP, and 1D-CNN models on your preprocessed ISL dataset and choose
            which model powers live detection
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Select
            value={datasetMode}
            onValueChange={(v) =>
              setDatasetMode(v as "combined" | "static_only" | "dynamic_only")
            }
          >
            <SelectTrigger className="w-[175px] h-9 rounded-lg text-xs">
              <SelectValue placeholder="Dataset mode" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="combined">Combined (Images + Videos)</SelectItem>
              <SelectItem value="static_only">Static Images Only</SelectItem>
              <SelectItem value="dynamic_only">Real Videos Only</SelectItem>
            </SelectContent>
          </Select>
          <Button variant="outline" size="sm" onClick={load} className="gap-2">
            <RefreshCw className="h-4 w-4" />
            Refresh
          </Button>
          <Button
            size="sm"
            onClick={() => handleTrain(["svm", "mlp", "cnn1d"])}
            disabled={job?.status === "running" || !!error}
            className="gap-2"
          >
            {job?.status === "running" && job.job_type === "train" ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4" />
            )}
            Train All Models
          </Button>
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-2xl bg-destructive/10 border border-destructive/25 text-sm flex items-start gap-3">
          <AlertCircle className="h-5 w-5 text-destructive shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold text-foreground">Notice</p>
            <p className="text-muted-foreground">{error}</p>
          </div>
        </div>
      )}

      {notice && (
        <div className="p-4 rounded-2xl bg-success/10 border border-success/25 text-sm flex items-center gap-2 text-success font-medium">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          {notice}
        </div>
      )}

      {/* Live Training Progress & Logs */}
      {job && job.status !== "idle" && (
        <div className="lavender-panel p-5 space-y-3">
          <div className="flex items-center justify-between text-sm">
            <span className="font-semibold text-foreground">
              {job.job_type?.toUpperCase()} Job — {job.status.toUpperCase()}
            </span>
            <span className="font-semibold text-primary">{job.progress.toFixed(1)}%</span>
          </div>
          <Progress value={job.progress} className="h-2.5" />
          <p className="text-xs text-muted-foreground">{job.message}</p>
          {job.logs.length > 0 && (
            <pre className="p-3 rounded-xl bg-background border border-border text-[11px] max-h-40 overflow-y-auto whitespace-pre-wrap text-muted-foreground">
              {job.logs.slice(-15).join("\n")}
            </pre>
          )}
        </div>
      )}

      {/* Model Cards */}
      {!loading && models.length > 0 && (
        <div className="grid md:grid-cols-2 gap-5">
          {models.map((m) => {
            const isSelected = activeModel === m.model_id;
            const canSelect = m.status === "trained" || m.status === "baseline_ready";
            return (
              <div
                key={m.model_id}
                className={`feature-card space-y-4 ${
                  isSelected ? "ring-2 ring-primary border-primary/50" : ""
                }`}
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <Cpu className="h-4 w-4 text-primary" />
                      <h3 className="font-bold text-foreground">{m.model_name}</h3>
                    </div>
                    <p className="text-xs text-muted-foreground">{m.framework}</p>
                  </div>
                  <div className="flex flex-col items-end gap-1.5">
                    {isSelected && (
                      <Badge className="bg-primary text-primary-foreground text-[11px]">
                        Active
                      </Badge>
                    )}
                    <Badge
                      variant="secondary"
                      className={
                        m.status === "trained"
                          ? "bg-success/15 text-success border-0 text-[11px]"
                          : m.status === "baseline_ready"
                          ? "bg-primary/10 text-primary border-0 text-[11px]"
                          : "text-muted-foreground text-[11px]"
                      }
                    >
                      {m.status === "trained"
                        ? "Trained"
                        : m.status === "baseline_ready"
                        ? "Non-ML Baseline"
                        : m.status === "dependency_missing"
                        ? "Package Missing"
                        : "Missing Model File"}
                    </Badge>
                  </div>
                </div>

                <p className="text-sm text-muted-foreground leading-relaxed">
                  {m.description}
                </p>

                <div className="grid grid-cols-2 gap-2 text-xs p-3 rounded-xl bg-secondary/50">
                  <div className="flex items-center gap-1.5">
                    <HardDrive className="h-3.5 w-3.5 text-primary" />
                    <span className="text-muted-foreground">Size:</span>
                    <strong className="text-foreground">
                      {m.file_size_kb > 0 ? `${m.file_size_kb} KB` : "—"}
                    </strong>
                  </div>
                  <div>
                    <span className="text-muted-foreground">Classes:</span>{" "}
                    <strong className="text-foreground">{m.num_classes}</strong>
                  </div>
                  {m.metrics && (
                    <>
                      <div>
                        <span className="text-muted-foreground">Accuracy:</span>{" "}
                        <strong className="text-foreground">
                          {(m.metrics.accuracy * 100).toFixed(2)}%
                        </strong>
                      </div>
                      <div>
                        <span className="text-muted-foreground">F1-Score:</span>{" "}
                        <strong className="text-primary">
                          {(m.metrics.f1_score * 100).toFixed(2)}%
                        </strong>
                      </div>
                    </>
                  )}
                </div>

                {!m.dependency_ready && (
                  <p className="text-xs text-warning bg-warning/10 p-2.5 rounded-lg">
                    Missing dependency. For 1D-CNN, run:{" "}
                    <code>pip install tensorflow-cpu==2.16.2</code>
                  </p>
                )}

                {m.error && (
                  <p className="text-xs text-destructive bg-destructive/10 p-2.5 rounded-lg">
                    {m.error}
                  </p>
                )}

                <div className="flex flex-wrap gap-2 pt-1">
                  <Button
                    size="sm"
                    variant={isSelected ? "secondary" : "default"}
                    disabled={!canSelect || isSelected}
                    onClick={() => handleSelect(m.model_id)}
                  >
                    {isSelected ? "Currently Selected" : "Select Active Model"}
                  </Button>

                  {m.is_ml && (
                    <Button
                      size="sm"
                      variant="outline"
                      disabled={job?.status === "running" || !m.dependency_ready}
                      onClick={() => handleTrain([m.model_id])}
                      className="gap-1.5"
                    >
                      <Play className="h-3.5 w-3.5" />
                      {m.status === "trained" ? "Retrain" : "Train"}
                    </Button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
