import { useEffect, useState } from "react";
import {
  Database,
  ExternalLink,
  AlertTriangle,
  CheckCircle2,
  RefreshCw,
  Play,
  Loader2,
  FileWarning,
  Info,
} from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import {
  api,
  DatasetRegistryResponse,
  DatasetStatusResponse,
  JobStatusResponse,
} from "@/lib/api";

export function DatasetPage() {
  const [registry, setRegistry] = useState<DatasetRegistryResponse | null>(null);
  const [status, setStatus] = useState<DatasetStatusResponse | null>(null);
  const [job, setJob] = useState<JobStatusResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadAll = async () => {
    setLoading(true);
    setError(null);
    try {
      const [reg, st, jb] = await Promise.all([
        api.getDatasetRegistry(),
        api.getDatasetStatus(true),
        api.getTrainingStatus(),
      ]);
      setRegistry(reg);
      setStatus(st);
      setJob(jb);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not reach FastAPI backend to inspect dataset folders."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  useEffect(() => {
    if (job?.status !== "running") return;
    const timer = setInterval(async () => {
      try {
        const jb = await api.getTrainingStatus();
        setJob(jb);
        if (jb.status !== "running") {
          loadAll();
        }
      } catch {
        // ignore transient poll error
      }
    }, 2000);
    return () => clearInterval(timer);
  }, [job?.status]);

  const handlePreprocess = async () => {
    setError(null);
    try {
      await api.startPreprocess({ sequence_length: 20, min_detection_confidence: 0.5 });
      const jb = await api.getTrainingStatus();
      setJob(jb);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start preprocessing.");
    }
  };

  const classChartData =
    status?.raw.classes
      .filter((c) => c.count > 0)
      .map((c) => ({ label: c.label, count: c.count })) || [];

  return (
    <div className="space-y-6 animate-fade-in">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-foreground">Dataset Information</h2>
          <p className="text-sm text-muted-foreground">
            Verified public Indian Sign Language (ISL) datasets, local folder scanner, and
            MediaPipe landmark preprocessing
          </p>
        </div>
        <div className="flex gap-2">
          <Button variant="outline" size="sm" onClick={loadAll} className="gap-2">
            <RefreshCw className="h-4 w-4" />
            Rescan
          </Button>
          {status?.raw.raw_available && (
            <Button
              size="sm"
              onClick={handlePreprocess}
              disabled={job?.status === "running"}
              className="gap-2"
            >
              {job?.status === "running" && job.job_type === "preprocess" ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Play className="h-4 w-4" />
              )}
              Extract Landmarks
            </Button>
          )}
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-2xl bg-destructive/10 border border-destructive/25 text-sm flex items-start gap-3">
          <AlertTriangle className="h-5 w-5 text-destructive shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold text-foreground">Error</p>
            <p className="text-muted-foreground">{error}</p>
          </div>
        </div>
      )}

      {/* Active preprocessing job banner */}
      {job && job.job_type === "preprocess" && job.status !== "idle" && (
        <div className="lavender-panel p-5 space-y-2.5">
          <div className="flex items-center justify-between text-sm">
            <span className="font-semibold text-foreground">
              Preprocessing Status: {job.status.toUpperCase()}
            </span>
            <span className="text-primary font-semibold">{job.progress.toFixed(1)}%</span>
          </div>
          <Progress value={job.progress} className="h-2.5" />
          <p className="text-xs text-muted-foreground">{job.message}</p>
        </div>
      )}

      {/* Local Dataset Status */}
      {!loading && status && (
        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="feature-card space-y-1.5">
            <span className="text-xs font-semibold uppercase text-muted-foreground">
              Local Status
            </span>
            <p className="text-lg font-bold text-foreground capitalize">
              {status.readiness.replace(/_/g, " ")}
            </p>
            <p className="text-xs text-muted-foreground">{status.raw.dataset_name || "No folder loaded"}</p>
          </div>
          <div className="feature-card space-y-1.5">
            <span className="text-xs font-semibold uppercase text-muted-foreground">
              Valid Raw Samples
            </span>
            <p className="text-lg font-bold text-foreground">{status.raw.total_samples}</p>
            <p className="text-xs text-muted-foreground">
              {status.raw.image_count} image(s) • {status.raw.video_count} video(s)
            </p>
          </div>
          <div className="feature-card space-y-1.5">
            <span className="text-xs font-semibold uppercase text-muted-foreground">
              Available Classes
            </span>
            <p className="text-lg font-bold text-foreground">{status.raw.total_classes}</p>
            <p className="text-xs text-muted-foreground">
              {status.raw.corrupted_count} corrupted file(s) detected
            </p>
          </div>
          <div className="feature-card space-y-1.5">
            <span className="text-xs font-semibold uppercase text-muted-foreground">
              Preprocessed File
            </span>
            <p className="text-lg font-bold text-foreground">
              {status.processed.processed_available ? "Available" : "Pending"}
            </p>
            <p className="text-xs text-muted-foreground">
              {status.processed.processed_available
                ? `${status.processed.metadata.static_samples || 0} static • ${
                    status.processed.metadata.sequence_samples || 0
                  } sequence`
                : "Extract landmarks before training"}
            </p>
          </div>
        </div>
      )}

      {/* Per-source breakdown (ISLAN + INCLUDE) */}
      {status?.raw.dataset_breakdown &&
        Object.keys(status.raw.dataset_breakdown).length > 0 && (
          <div className="feature-card space-y-3">
            <h3 className="font-semibold text-foreground text-base">
              Detected Dataset Sources
            </h3>
            <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3 text-xs">
              {Object.entries(status.raw.dataset_breakdown).map(([src, info]) => (
                <div
                  key={src}
                  className="p-3.5 rounded-xl bg-secondary/60 border border-primary/15 space-y-1"
                >
                  <p className="font-bold text-foreground text-sm">{src}</p>
                  <p className="text-muted-foreground">
                    {info.images} image(s) • {info.videos} video(s) • {info.num_classes} class(es)
                  </p>
                  {info.corrupted > 0 && (
                    <p className="text-warning font-medium">{info.corrupted} corrupted file(s)</p>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

      {/* Overlap / folder warnings */}
      {status?.raw.warnings && status.raw.warnings.length > 0 && (
        <div className="feature-card border-warning/40 space-y-1.5 text-xs">
          <div className="flex items-center gap-2 text-warning font-semibold text-sm">
            <AlertTriangle className="h-4 w-4" />
            Dataset Warnings
          </div>
          <ul className="list-disc pl-5 text-muted-foreground space-y-1">
            {status.raw.warnings.map((w, idx) => (
              <li key={idx}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Preprocessing Metadata */}
      {status?.processed.processed_available && status.processed.metadata && (
        <div className="feature-card space-y-2 text-sm">
          <div className="flex items-center gap-2 text-success font-semibold">
            <CheckCircle2 className="h-4 w-4" />
            Processed Landmark Dataset Ready
          </div>
          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs text-muted-foreground pt-1">
            <div>
              <strong className="text-foreground">Feature vector:</strong>{" "}
              {status.processed.metadata.feature_dim} floats (2 hands × 21 × 3)
            </div>
            <div>
              <strong className="text-foreground">Sequence length:</strong>{" "}
              {status.processed.metadata.sequence_length} frames
            </div>
            <div>
              <strong className="text-foreground">Skipped (no hand):</strong>{" "}
              {status.processed.metadata.skipped_no_hand ?? 0}
            </div>
            <div>
              <strong className="text-foreground">Signer metadata:</strong>{" "}
              {status.processed.metadata.has_signer_or_session_groups ? "Yes" : "No"}
            </div>
          </div>
        </div>
      )}

      {/* Class distribution chart */}
      {classChartData.length > 0 && (
        <div className="feature-card space-y-3">
          <h3 className="font-semibold text-foreground text-base">
            Raw Dataset Class Distribution
          </h3>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E5E0F5" />
                <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                <YAxis />
                <Tooltip />
                <Bar dataKey="count" fill="#8B5CF6" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Corrupted files warning */}
      {status && status.raw.corrupted_count > 0 && (
        <div className="feature-card border-warning/40 space-y-2">
          <div className="flex items-center gap-2 text-warning font-semibold text-sm">
            <FileWarning className="h-4 w-4" />
            Corrupted / Invalid Files Detected ({status.raw.corrupted_count})
          </div>
          <ul className="text-xs text-muted-foreground space-y-1 max-h-40 overflow-y-auto">
            {status.raw.corrupted_files.map((cf) => (
              <li key={cf.file}>
                <code className="text-foreground">{cf.file}</code> — {cf.reason}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Existing ASL image disclosure */}
      {registry?.existing_frontend_assets && (
        <div className="p-4 rounded-2xl bg-warning/10 border border-warning/30 flex items-start gap-3 text-sm">
          <Info className="h-5 w-5 text-warning shrink-0 mt-0.5" />
          <div className="space-y-1">
            <p className="font-semibold text-foreground">
              Important Disclosure: Existing Images in{" "}
              <code className="text-xs">{registry.existing_frontend_assets.path}</code>
            </p>
            <p className="text-muted-foreground text-xs leading-relaxed">
              {registry.existing_frontend_assets.warning}
            </p>
          </div>
        </div>
      )}

      {/* Verified Public ISL Dataset Registry */}
      <div className="space-y-4">
        <h3 className="text-lg font-semibold text-foreground flex items-center gap-2">
          <Database className="h-5 w-5 text-primary" />
          Verified Public Indian Sign Language (ISL) Datasets
        </h3>

        <div className="grid gap-5">
          {registry?.datasets.map((ds) => (
            <div key={ds.id} className="feature-card space-y-3">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <h4 className="font-bold text-foreground text-base">{ds.name}</h4>
                    <Badge className="bg-primary/15 text-primary hover:bg-primary/15 border-0 text-[11px]">
                      {ds.license}
                    </Badge>
                    <Badge variant="secondary" className="capitalize text-[11px]">
                      {ds.data_type} • {ds.static_or_dynamic}
                    </Badge>
                  </div>
                  <p className="text-xs text-muted-foreground">
                    <strong>Source:</strong> {ds.source} ({ds.identifier})
                  </p>
                </div>
                <Button asChild variant="outline" size="sm" className="gap-1.5 shrink-0">
                  <a href={ds.url} target="_blank" rel="noreferrer">
                    Open Source
                    <ExternalLink className="h-3.5 w-3.5" />
                  </a>
                </Button>
              </div>

              <div className="grid md:grid-cols-2 gap-3 text-xs">
                <div className="p-3 rounded-xl bg-secondary/50 space-y-1">
                  <p className="font-semibold text-foreground">Available Signs / Scope</p>
                  <p className="text-muted-foreground leading-relaxed">{ds.classes_scope}</p>
                </div>
                <div className="p-3 rounded-xl bg-secondary/50 space-y-1">
                  <p className="font-semibold text-foreground">Reported Size &amp; Placement</p>
                  <p className="text-muted-foreground leading-relaxed">
                    {ds.reported_samples} Place under{" "}
                    <code className="px-1 py-0.5 rounded bg-background border border-border">
                      {ds.placement_folder}
                    </code>
                  </p>
                </div>
              </div>

              <div className="space-y-1.5 text-xs">
                <p className="font-semibold text-foreground">Known Limitations</p>
                <ul className="list-disc pl-5 text-muted-foreground space-y-1">
                  {ds.limitations.map((lim, i) => (
                    <li key={i}>{lim}</li>
                  ))}
                </ul>
              </div>

              <p className="text-[11px] text-muted-foreground border-t border-border/60 pt-2">
                <strong>ISL vs. ASL note:</strong> {ds.asl_overlap_note}
              </p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
