import { useEffect, useState } from "react";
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
import { AlertCircle, Clock, RefreshCw, Scale } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  api,
  StaticComparisonModelRecord,
  StaticComparisonResponse,
} from "@/lib/api";

function StaticConfusionMatrix({
  record,
  title,
}: {
  record: StaticComparisonModelRecord;
  title: string;
}) {
  const { confusion_matrix: cm, labels, confusion_matrix_note: cmNote } = record;
  if (!cm || cm.length === 0 || !labels || labels.length === 0) {
    return (
      <div className="feature-card text-sm text-muted-foreground space-y-1">
        <p className="font-semibold text-foreground">{title}</p>
        <p>
          {cmNote || "Confusion matrix not available yet."}
        </p>
      </div>
    );
  }
  const maxVal = Math.max(1, ...cm.flat());

  return (
    <div className="feature-card space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="font-semibold text-sm text-foreground">{title}</h4>
        <div className="flex items-center gap-2">
          {record.confusion_matrix_aggregated && (
            <Badge variant="outline" className="text-[11px]">
              Summed ({record.evaluated_folds ?? 1} folds)
            </Badge>
          )}
          <Badge variant="secondary" className="text-[11px]">
            {labels.length}×{labels.length}
          </Badge>
        </div>
      </div>
      {cmNote && (
        <p className="text-xs text-muted-foreground">{cmNote}</p>
      )}
      <div className="overflow-x-auto pb-1">
        <table className="border-collapse text-[11px] min-w-max">
          <thead>
            <tr>
              <th className="p-1.5 text-muted-foreground font-medium text-left">
                True \ Pred
              </th>
              {labels.map((lbl) => (
                <th
                  key={lbl}
                  className="p-1.5 text-foreground font-semibold text-center min-w-[32px]"
                >
                  {lbl}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {cm.map((row, rIdx) => (
              <tr key={labels[rIdx] || rIdx}>
                <td className="p-1.5 font-semibold text-foreground pr-3">
                  {labels[rIdx]}
                </td>
                {row.map((val, cIdx) => {
                  const intensity = val / maxVal;
                  const bg =
                    val === 0
                      ? "rgba(237, 233, 254, 0.35)"
                      : rIdx === cIdx
                      ? `rgba(124, 58, 237, ${0.22 + intensity * 0.72})`
                      : `rgba(239, 68, 68, ${0.18 + intensity * 0.65})`;
                  const color =
                    intensity > 0.55 && val > 0 ? "#ffffff" : "#1e1b4b";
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

export function ModelPerformanceComparisonPage() {
  const [data, setData] = useState<StaticComparisonResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getStaticComparison();
      setData(res);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not load comparison results from backend."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const individualRecords = data?.records || [];
  const svmRecord =
    data?.models?.hog_svm ||
    individualRecords.find((r) => r.model_id === "hog_svm") ||
    null;
  const cnnRecord =
    data?.models?.cnn2d ||
    individualRecords.find((r) => r.model_id === "cnn2d") ||
    null;
  const summaryRecords =
    data?.summary_records && data.summary_records.length > 0
      ? data.summary_records
      : [svmRecord, cnnRecord].filter(
          (r): r is StaticComparisonModelRecord => r !== null
        );
  const available = data?.status === "completed" && summaryRecords.length > 0;
  const hasMultipleFolds =
    individualRecords.length > summaryRecords.length ||
    summaryRecords.some((r) => (r.evaluated_folds ?? 0) > 1);

  const accuracyChartData = [svmRecord, cnnRecord]
    .filter((r): r is StaticComparisonModelRecord => r !== null)
    .map((r) => ({
      name: r.model_name,
      Accuracy: Number((r.accuracy * 100).toFixed(2)),
    }));

  const metricsChartData = [svmRecord, cnnRecord]
    .filter((r): r is StaticComparisonModelRecord => r !== null)
    .map((r) => ({
      name: r.model_name,
      "Macro Precision": Number((r.macro_precision * 100).toFixed(2)),
      "Macro Recall": Number((r.macro_recall * 100).toFixed(2)),
      "Macro F1": Number((r.macro_f1_score * 100).toFixed(2)),
      "Weighted F1": Number((r.weighted_f1_score * 100).toFixed(2)),
    }));

  const timeChartData = [svmRecord, cnnRecord]
    .filter((r): r is StaticComparisonModelRecord => r !== null)
    .map((r) => ({
      name: r.model_name,
      "Train Time (s)": r.training_duration_sec,
      "Predict Time (s)": r.prediction_duration_sec,
    }));

  // Build per-class side-by-side comparison only when real per-class records exist
  const perClassLabels = Array.from(
    new Set([
      ...(svmRecord?.per_class || []).map((p) => p.class_label),
      ...(cnnRecord?.per_class || []).map((p) => p.class_label),
    ])
  ).sort();

  const svmPerClassMap = new Map(
    (svmRecord?.per_class || []).map((p) => [p.class_label, p])
  );
  const cnnPerClassMap = new Map(
    (cnnRecord?.per_class || []).map((p) => [p.class_label, p])
  );

  return (
    <div className="space-y-6 animate-fade-in">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Scale className="h-5 w-5 text-primary" />
            <h2 className="text-2xl font-bold text-foreground">
              Model Performance Comparison
            </h2>
          </div>
          <p className="text-sm text-muted-foreground">
            ISLAN static sign images only: HOG + SVM vs Lightweight 2D-CNN (same
            samples, same class mapping, same signer-independent folds)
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
            <p className="font-semibold text-foreground">
              Backend Connection Error
            </p>
            <p className="text-muted-foreground">{error}</p>
          </div>
        </div>
      )}

      {!loading && !error && !available && (
        <div className="lavender-panel p-8 text-center space-y-4">
          <div className="w-14 h-14 mx-auto rounded-2xl bg-background border border-primary/20 flex items-center justify-center">
            <Clock className="h-7 w-7 text-primary" />
          </div>
          <div className="space-y-2 max-w-xl mx-auto">
            <h3 className="text-xl font-bold text-foreground">
              Evaluation not available yet
            </h3>
            <p className="text-sm text-muted-foreground">
              Neither the <strong>SVM (HOG Features)</strong> model nor the{" "}
              <strong>2D-CNN (Static RGB Images)</strong> model has been trained
              or evaluated yet. This page displays only real evaluation results
              and never shows placeholder scores or an artificial winner.
            </p>
            <div className="flex flex-wrap justify-center gap-2 pt-2">
              <Badge variant="outline">ISLAN Static Only</Badge>
              <Badge variant="outline">No MLP Included</Badge>
              <Badge variant="outline">1D-CNN Excluded</Badge>
              <Badge variant="outline">Leave-One-Signer-Out Ready</Badge>
            </div>
          </div>
        </div>
      )}

      {available && data && (
        <>
          {/* Side-by-side Aggregated Metrics Table */}
          <div className="feature-card overflow-x-auto">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
              <h3 className="text-base font-semibold text-foreground">
                Side-by-Side Aggregated Metrics Summary
              </h3>
              <div className="flex flex-wrap items-center gap-2">
                {Object.keys(data.class_mapping || {}).length > 0 && (
                  <Badge variant="secondary" className="text-[11px]">
                    {Object.keys(data.class_mapping).length} overall classes
                  </Badge>
                )}
                <Badge variant="outline" className="text-[11px]">
                  Macro metrics: supported test classes only
                </Badge>
              </div>
            </div>
            <table className="w-full text-sm text-left border-collapse">
              <thead>
                <tr className="border-b border-border text-xs uppercase text-muted-foreground">
                  <th className="py-3 pr-4">Model</th>
                  <th className="py-3 px-3">Evaluation</th>
                  <th className="py-3 px-3">Folds</th>
                  <th className="py-3 px-3">Classes</th>
                  <th className="py-3 px-3">Accuracy</th>
                  <th className="py-3 px-3">Macro Prec.</th>
                  <th className="py-3 px-3">Macro Rec.</th>
                  <th className="py-3 px-3">Macro F1</th>
                  <th className="py-3 px-3">Weighted F1</th>
                  <th className="py-3 px-3">Mean Train (s)</th>
                  <th className="py-3 pl-3">Mean Predict (s)</th>
                </tr>
              </thead>
              <tbody>
                {summaryRecords.map((r) => (
                  <tr
                    key={`${r.model_id}-${r.evaluation_fold}`}
                    className="border-b border-border/60"
                  >
                    <td className="py-3 pr-4 font-semibold text-foreground">
                      {r.model_name}
                    </td>
                    <td className="py-3 px-3 text-xs text-muted-foreground">
                      {r.evaluation_fold}
                    </td>
                    <td className="py-3 px-3 text-xs">
                      <span className="font-semibold">
                        {r.evaluated_folds ?? 1}
                      </span>
                      {(r.skipped_folds ?? 0) > 0 && (
                        <span className="text-muted-foreground ml-1">
                          ({r.skipped_folds} skipped)
                        </span>
                      )}
                    </td>
                    <td className="py-3 px-3 text-xs">
                      <span className="font-semibold">
                        {r.supported_test_classes ?? "—"}/{r.total_classes ?? "—"}
                      </span>
                      {r.min_supported_test_classes_per_fold !== undefined &&
                        r.max_supported_test_classes_per_fold !== undefined &&
                        r.min_supported_test_classes_per_fold !==
                          r.max_supported_test_classes_per_fold && (
                          <span className="block text-[11px] text-muted-foreground">
                            {r.min_supported_test_classes_per_fold}–
                            {r.max_supported_test_classes_per_fold}/fold
                          </span>
                        )}
                    </td>
                    <td className="py-3 px-3 font-medium">
                      {(r.accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 px-3">
                      {(r.macro_precision * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 px-3">
                      {(r.macro_recall * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 px-3 font-semibold text-primary">
                      {(r.macro_f1_score * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 px-3">
                      {(r.weighted_f1_score * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 px-3">{r.training_duration_sec}</td>
                    <td className="py-3 pl-3">{r.prediction_duration_sec}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Accuracy & Classification Metrics Charts */}
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="feature-card space-y-4">
              <h3 className="text-base font-semibold text-foreground">
                Accuracy Comparison (%)
              </h3>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={accuracyChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E5E0F5" />
                    <XAxis dataKey="name" />
                    <YAxis domain={[0, 100]} unit="%" />
                    <Tooltip />
                    <Bar dataKey="Accuracy" fill="#7C3AED" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="feature-card space-y-4">
              <h3 className="text-base font-semibold text-foreground">
                Precision, Recall &amp; F1 Comparison (%)
              </h3>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={metricsChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E5E0F5" />
                    <XAxis dataKey="name" />
                    <YAxis domain={[0, 100]} unit="%" />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="Macro Precision" fill="#A78BFA" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Macro Recall" fill="#C4B5FD" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Macro F1" fill="#7C3AED" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Weighted F1" fill="#5B21B6" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Timing Chart */}
          <div className="feature-card space-y-4">
            <h3 className="text-base font-semibold text-foreground">
              Training &amp; Prediction Time (seconds)
            </h3>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={timeChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E0F5" />
                  <XAxis dataKey="name" />
                  <YAxis unit="s" />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="Train Time (s)" fill="#7C3AED" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Predict Time (s)" fill="#A78BFA" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Confusion Matrices */}
          <div className="grid gap-6">
            {svmRecord && (
              <StaticConfusionMatrix
                record={svmRecord}
                title="SVM (HOG Features) — Confusion Matrix"
              />
            )}
            {cnnRecord && (
              <StaticConfusionMatrix
                record={cnnRecord}
                title="2D-CNN (Static RGB Images) — Confusion Matrix"
              />
            )}
          </div>

          {/* Per-Class Comparison */}
          {perClassLabels.length > 0 && (
            <div className="feature-card overflow-x-auto">
              <h3 className="text-base font-semibold text-foreground mb-4">
                Per-Class F1-Score Comparison
              </h3>
              <table className="w-full text-sm text-left border-collapse">
                <thead>
                  <tr className="border-b border-border text-xs uppercase text-muted-foreground">
                    <th className="py-2 pr-4">Class</th>
                    <th className="py-2 px-3">SVM F1</th>
                    <th className="py-2 px-3">2D-CNN F1</th>
                    <th className="py-2 pl-3">Support</th>
                  </tr>
                </thead>
                <tbody>
                  {perClassLabels.map((lbl) => {
                    const s = svmPerClassMap.get(lbl);
                    const c = cnnPerClassMap.get(lbl);
                    return (
                      <tr key={lbl} className="border-b border-border/50">
                        <td className="py-2 pr-4 font-semibold">{lbl}</td>
                        <td className="py-2 px-3">
                          {s ? `${(s.f1_score * 100).toFixed(2)}%` : "—"}
                        </td>
                        <td className="py-2 px-3">
                          {c ? `${(c.f1_score * 100).toFixed(2)}%` : "—"}
                        </td>
                        <td className="py-2 pl-3">
                          {s?.support ?? c?.support ?? "—"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* Individual Fold Results (preserved for inspection) */}
          {hasMultipleFolds && (
            <div className="feature-card overflow-x-auto">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                <h3 className="text-base font-semibold text-foreground">
                  Individual Fold Results
                </h3>
                <Badge variant="secondary" className="text-[11px]">
                  {individualRecords.length} fold record(s)
                </Badge>
              </div>
              <table className="w-full text-sm text-left border-collapse">
                <thead>
                  <tr className="border-b border-border text-xs uppercase text-muted-foreground">
                    <th className="py-2 pr-4">Model</th>
                    <th className="py-2 px-3">Fold</th>
                    <th className="py-2 px-3">Status</th>
                    <th className="py-2 px-3">Supported Classes</th>
                    <th className="py-2 px-3">Test Samples</th>
                    <th className="py-2 px-3">Accuracy</th>
                    <th className="py-2 px-3">Macro F1</th>
                    <th className="py-2 px-3">Weighted F1</th>
                    <th className="py-2 pl-3">Train (s)</th>
                  </tr>
                </thead>
                <tbody>
                  {individualRecords.map((r, idx) => {
                    const isUnavailable =
                      r.status === "skipped" ||
                      r.status === "unsupported" ||
                      r.status === "unavailable" ||
                      r.status === "failed" ||
                      r.status === "not_available" ||
                      r.test_samples === 0;
                    return (
                      <tr
                        key={`${r.model_id}-${r.evaluation_fold}-${idx}`}
                        className="border-b border-border/50"
                      >
                        <td className="py-2 pr-4 font-semibold">{r.model_name}</td>
                        <td className="py-2 px-3 text-xs text-muted-foreground">
                          {r.evaluation_fold}
                        </td>
                        <td className="py-2 px-3 text-xs">
                          {isUnavailable ? (
                            <Badge variant="outline">
                              {r.status || "unavailable"}
                            </Badge>
                          ) : (
                            <Badge variant="secondary">evaluated</Badge>
                          )}
                        </td>
                        <td className="py-2 px-3 text-xs">
                          {isUnavailable
                            ? "—"
                            : `${r.supported_test_classes ?? "—"}/${r.total_classes ?? "—"}`}
                        </td>
                        <td className="py-2 px-3">{r.test_samples}</td>
                        <td className="py-2 px-3">
                          {isUnavailable
                            ? "—"
                            : `${(r.accuracy * 100).toFixed(2)}%`}
                        </td>
                        <td className="py-2 px-3">
                          {isUnavailable
                            ? "—"
                            : `${(r.macro_f1_score * 100).toFixed(2)}%`}
                        </td>
                        <td className="py-2 px-3">
                          {isUnavailable
                            ? "—"
                            : `${(r.weighted_f1_score * 100).toFixed(2)}%`}
                        </td>
                        <td className="py-2 pl-3">
                          {isUnavailable ? "—" : r.training_duration_sec}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* Evaluation Summary & Warnings */}
          <div className="feature-card space-y-2 text-sm">
            <h3 className="text-base font-semibold text-foreground">
              Evaluation Summary &amp; Limitations
            </h3>
            <p className="text-muted-foreground">{data.scope_note}</p>
            <p className="text-muted-foreground">
              <strong>Dataset:</strong> {data.dataset_name} |{" "}
              <strong>Strategy:</strong> {data.evaluation_strategy} |{" "}
              <strong>Macro Scope:</strong> Supported test classes only (absent classes excluded from fold macro denominator)
            </p>
            {data.evaluated_folds_by_model &&
              Object.keys(data.evaluated_folds_by_model).length > 0 && (
                <p className="text-muted-foreground">
                  <strong>Evaluated folds:</strong>{" "}
                  {Object.entries(data.evaluated_folds_by_model)
                    .map(([k, v]) => `${k}: ${v}`)
                    .join(" | ")}
                </p>
              )}
            {data.unavailable_models && data.unavailable_models.length > 0 && (
              <p className="text-xs text-muted-foreground">
                <strong>Unavailable models (no valid folds):</strong>{" "}
                {data.unavailable_models.join(", ")}
              </p>
            )}
            {data.warnings.length > 0 && (
              <ul className="list-disc pl-5 text-xs text-muted-foreground space-y-1">
                {data.warnings.map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            )}
          </div>
        </>
      )}
    </div>
  );
}
