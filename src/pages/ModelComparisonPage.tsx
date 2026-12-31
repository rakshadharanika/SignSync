import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import { Trophy, Clock, AlertCircle, Database, RefreshCw } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { api, EvaluationResponse, ModelMetrics } from "@/lib/api";

function ConfusionMatrixGrid({ metrics, title }: { metrics: ModelMetrics; title: string }) {
  const { confusion_matrix: cm, labels } = metrics;
  const maxVal = Math.max(1, ...cm.flat());
  const tooLarge = labels.length > 15;

  return (
    <div className="feature-card space-y-3">
      <div className="flex items-center justify-between gap-2">
        <h4 className="font-semibold text-sm text-foreground">{title}</h4>
        <Badge variant="secondary" className="text-[11px]">
          {labels.length}×{labels.length}
        </Badge>
      </div>
      {tooLarge ? (
        <p className="text-xs text-muted-foreground">
          Scroll horizontally to inspect all {labels.length} classes. Diagonal cells represent
          correct predictions.
        </p>
      ) : null}
      <div className="overflow-x-auto pb-1">
        <table className="border-collapse text-[11px] min-w-max">
          <thead>
            <tr>
              <th className="p-1.5 text-muted-foreground font-medium text-left">
                True \ Pred
              </th>
              {labels.map((lbl) => (
                <th key={lbl} className="p-1.5 text-foreground font-semibold text-center min-w-[32px]">
                  {lbl}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {cm.map((row, rIdx) => (
              <tr key={labels[rIdx] || rIdx}>
                <td className="p-1.5 font-semibold text-foreground pr-3">{labels[rIdx]}</td>
                {row.map((val, cIdx) => {
                  const intensity = val / maxVal;
                  const bg =
                    val === 0
                      ? "rgba(237, 233, 254, 0.35)"
                      : rIdx === cIdx
                      ? `rgba(124, 58, 237, ${0.22 + intensity * 0.72})`
                      : `rgba(239, 68, 68, ${0.18 + intensity * 0.65})`;
                  const color = intensity > 0.55 && val > 0 ? "#ffffff" : "#1e1b4b";
                  return (
                    <td
                      key={cIdx}
                      className="p-1.5 text-center font-medium border border-background rounded"
                      style={{ backgroundColor: bg, color }}
                      title={`True: ${labels[rIdx]}, Predicted: ${labels[cIdx]} (${val})`}
                    >
                      {val}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function ModelComparisonPage() {
  const [report, setReport] = useState<EvaluationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.getEvaluation();
      setReport(data);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Could not load evaluation results from backend."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const trainedEntries = Object.values(report?.models || {}).filter(
    (entry) => entry.status === "trained" && entry.metrics
  );

  const chartData = trainedEntries.map((entry) => ({
    name: entry.model_id.toUpperCase(),
    Accuracy: Number(((entry.metrics?.accuracy || 0) * 100).toFixed(2)),
    Precision: Number(((entry.metrics?.precision || 0) * 100).toFixed(2)),
    Recall: Number(((entry.metrics?.recall || 0) * 100).toFixed(2)),
    F1: Number(((entry.metrics?.f1_score || 0) * 100).toFixed(2)),
  }));

  return (
    <div className="space-y-6 animate-fade-in">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-foreground">
            Model Evaluation &amp; Comparison
          </h2>
          <p className="text-sm text-muted-foreground">
            Actual held-out test metrics comparing SVM, MLP, and 1D-CNN on the same dataset
            split
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={load} className="gap-2">
          <RefreshCw className="h-4 w-4" />
          Refresh
        </Button>
      </div>

      {error && (
        <div className="p-4 rounded-2xl bg-destructive/10 border border-destructive/25 text-sm flex items-start gap-3">
          <AlertCircle className="h-5 w-5 text-destructive shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold text-foreground">Backend Connection Error</p>
            <p className="text-muted-foreground">{error}</p>
          </div>
        </div>
      )}

      {!loading && !error && trainedEntries.length === 0 && (
        <div className="lavender-panel p-8 text-center space-y-4">
          <div className="w-14 h-14 mx-auto rounded-2xl bg-background border border-primary/20 flex items-center justify-center">
            <Clock className="h-7 w-7 text-primary" />
          </div>
          <div className="space-y-1.5 max-w-xl mx-auto">
            <h3 className="text-xl font-bold text-foreground">Training Pending</h3>
            <p className="text-sm text-muted-foreground">
              No real evaluation metrics exist yet because the models have not been trained on
              a preprocessed ISL dataset. This dashboard never displays fake or placeholder
              accuracy numbers.
            </p>
          </div>
          <div className="flex flex-wrap justify-center gap-3 pt-2">
            <Button asChild className="gap-2 rounded-xl">
              <Link to="/dataset">
                <Database className="h-4 w-4" />
                Go to Dataset Info
              </Link>
            </Button>
            <Button asChild variant="outline" className="rounded-xl bg-background">
              <Link to="/models">Open Model Management</Link>
            </Button>
          </div>
        </div>
      )}

      {trainedEntries.length > 0 && report && (
        <>
          {/* Best Model Highlight */}
          {report.best_model && (
            <div className="lavender-panel p-6 flex flex-col sm:flex-row sm:items-center gap-4">
              <div className="w-12 h-12 rounded-2xl bg-primary text-primary-foreground flex items-center justify-center shrink-0">
                <Trophy className="h-6 w-6" />
              </div>
              <div className="space-y-1">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-semibold uppercase tracking-wide text-primary">
                    Best Performing Model (Actual Test Set)
                  </span>
                  <Badge className="bg-primary text-primary-foreground uppercase">
                    {report.best_model}
                  </Badge>
                </div>
                <p className="text-sm font-medium text-foreground">
                  {report.best_model_reason}
                </p>
                {report.split_note && (
                  <p className="text-xs text-muted-foreground">
                    <strong>Split strategy:</strong> {report.split_strategy} —{" "}
                    {report.split_note}
                  </p>
                )}
              </div>
            </div>
          )}

          {/* Metrics Comparison Table */}
          <div className="feature-card overflow-x-auto">
            <h3 className="text-base font-semibold text-foreground mb-4">
              Quantitative Metrics Table
            </h3>
            <table className="w-full text-sm text-left border-collapse">
              <thead>
                <tr className="border-b border-border text-xs uppercase text-muted-foreground">
                  <th className="py-3 pr-4">Model</th>
                  <th className="py-3 px-3">Accuracy</th>
                  <th className="py-3 px-3">Precision</th>
                  <th className="py-3 px-3">Recall</th>
                  <th className="py-3 px-3">F1-Score</th>
                  <th className="py-3 px-3">Train Time</th>
                  <th className="py-3 px-3">Predict Time</th>
                  <th className="py-3 pl-3">Size</th>
                </tr>
              </thead>
              <tbody>
                {["svm", "mlp", "cnn1d"].map((id) => {
                  const entry = report.models[id];
                  const m = entry?.metrics;
                  const isBest = report.best_model === id;
                  return (
                    <tr
                      key={id}
                      className={`border-b border-border/60 ${
                        isBest ? "bg-primary/5" : ""
                      }`}
                    >
                      <td className="py-3 pr-4 font-semibold text-foreground">
                        <div className="flex items-center gap-2">
                          {entry?.model_name || id.toUpperCase()}
                          {isBest && (
                            <Badge className="text-[10px] bg-primary/15 text-primary border-0 hover:bg-primary/15">
                              Best
                            </Badge>
                          )}
                        </div>
                        <span className="text-[11px] font-normal text-muted-foreground">
                          {entry?.framework || (id === "cnn1d" ? "tensorflow/keras" : "scikit-learn")}
                        </span>
                      </td>
                      {m ? (
                        <>
                          <td className="py-3 px-3 font-medium">
                            {(m.accuracy * 100).toFixed(2)}%
                          </td>
                          <td className="py-3 px-3">{(m.precision * 100).toFixed(2)}%</td>
                          <td className="py-3 px-3">{(m.recall * 100).toFixed(2)}%</td>
                          <td className="py-3 px-3 font-semibold text-primary">
                            {(m.f1_score * 100).toFixed(2)}%
                          </td>
                          <td className="py-3 px-3">{m.training_time_seconds} s</td>
                          <td className="py-3 px-3">{m.prediction_time_ms} ms</td>
                          <td className="py-3 pl-3">{m.model_size_kb} KB</td>
                        </>
                      ) : (
                        <td colSpan={7} className="py-3 px-3 text-xs text-muted-foreground italic">
                          {entry?.error || "Not trained yet"}
                        </td>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
            {report.sequence_data_source === "static_replicated_window" && (
              <p className="mt-3 text-xs text-muted-foreground bg-secondary/70 p-3 rounded-xl">
                <strong>Note on 1D-CNN input:</strong> The current run used static images
                only, so 1D-CNN sequences were replicated into fixed windows to evaluate all
                three models on the same split.
              </p>
            )}
            {report.sequence_data_source === "mixed_real_and_static_replicated" && (
              <p className="mt-3 text-xs text-muted-foreground bg-secondary/70 p-3 rounded-xl">
                <strong>Mixed Static + Dynamic Run:</strong> Preserved{" "}
                <strong>{report.real_video_sequences ?? 0} real video sequence(s)</strong>{" "}
                for dynamic signs (e.g., ISLAN J/Z and INCLUDE words) and used replicated
                fixed windows for{" "}
                <strong>{report.static_image_samples ?? 0} static image(s)</strong> so all
                three models share the exact same split. Run with{" "}
                <code>--mode dynamic_only</code> to benchmark 1D-CNN solely on videos.
              </p>
            )}
            {report.sequence_data_source === "video_sequences" && (
              <p className="mt-3 text-xs text-success bg-success/10 p-3 rounded-xl">
                <strong>Pure Video Sequences:</strong> All{" "}
                <strong>{report.real_video_sequences ?? report.total_samples}</strong>{" "}
                samples used real temporal video sequences extracted from recordings.
              </p>
            )}
          </div>

          {/* Bar Chart */}
          <div className="feature-card space-y-4">
            <h3 className="text-base font-semibold text-foreground">
              Performance Comparison Chart (%)
            </h3>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E0F5" />
                  <XAxis dataKey="name" />
                  <YAxis domain={[0, 100]} unit="%" />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="Accuracy" fill="#7C3AED" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="Precision" fill="#A78BFA" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="Recall" fill="#C4B5FD" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="F1" fill="#5B21B6" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Confusion Matrices */}
          <div className="grid gap-6">
            {trainedEntries.map((entry) =>
              entry.metrics ? (
                <ConfusionMatrixGrid
                  key={entry.model_id}
                  metrics={entry.metrics}
                  title={`${entry.model_name} — Confusion Matrix`}
                />
              ) : null
            )}
          </div>
        </>
      )}
    </div>
  );
}
