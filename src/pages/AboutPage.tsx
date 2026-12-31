import {
  Target,
  Cpu,
  Layers,
  GitBranch,
  Rocket,
  BookOpen,
  AlertCircle,
} from "lucide-react";

export function AboutPage() {
  const stack = [
    { area: "Frontend", items: "React 18, TypeScript, Vite 7, Tailwind CSS, shadcn/ui, Recharts" },
    { area: "Hand Tracking", items: "MediaPipe Hands (21 landmarks/hand, up to 2 hands for ISL)" },
    { area: "Backend API", items: "FastAPI + Uvicorn (Python 3.10+), Pydantic" },
    { area: "ML & DL", items: "scikit-learn (SVM & MLP), TensorFlow/Keras (1D-CNN), joblib, NumPy" },
    { area: "Speech & Translation", items: "Web Speech Synthesis API (en-IN, ta-IN, hi-IN), Web Speech Recognition, Supabase Edge Functions" },
    { area: "Hardware Target", items: "Windows 11 laptop, 8 GB RAM, CPU-only inference & lightweight models" },
  ];

  return (
    <div className="space-y-6 animate-fade-in">
      <div className="lavender-panel p-6 sm:p-8 space-y-2">
        <span className="text-xs font-semibold uppercase tracking-wide text-primary">
          Final-Year Engineering Project
        </span>
        <h2 className="text-2xl sm:text-3xl font-bold text-foreground">
          Real-Time Sign Language to Voice Translation System
        </h2>
        <p className="text-sm sm:text-base text-muted-foreground max-w-3xl leading-relaxed">
          SignSpeak is an assistive communication system designed to empower people with
          hearing and speech impairments by translating Indian Sign Language (ISL) hand
          gestures into readable text and spoken voice in real time.
        </p>
      </div>

      <div className="grid md:grid-cols-2 gap-5">
        <div className="feature-card space-y-3">
          <div className="flex items-center gap-2 text-primary font-semibold">
            <AlertCircle className="h-5 w-5" />
            Problem Statement
          </div>
          <p className="text-sm text-muted-foreground leading-relaxed">
            Millions of deaf and hard-of-hearing individuals rely on sign language for daily
            communication, yet most hearing individuals do not understand Indian Sign
            Language (ISL). Many basic student prototypes only use fragile hard-coded rules
            or mix ASL images into ISL projects. There is a need for an honest, accessible,
            lightweight ML-powered system that works on standard consumer laptops with a
            regular webcam.
          </p>
        </div>

        <div className="feature-card space-y-3">
          <div className="flex items-center gap-2 text-primary font-semibold">
            <Target className="h-5 w-5" />
            Project Objectives
          </div>
          <ul className="text-sm text-muted-foreground space-y-1.5 list-disc pl-5">
            <li>Detect 1 or 2 hands in real time using MediaPipe (21 landmarks per hand).</li>
            <li>Support verified, properly licensed Indian Sign Language (ISL) datasets.</li>
            <li>Extract normalized landmark vectors and fixed-length frame sequences.</li>
            <li>Train, save, and compare three lightweight ML models: SVM, MLP, and 1D-CNN.</li>
            <li>Convert recognized signs into clear text and spoken voice (English, Tamil, Hindi).</li>
            <li>Preserve existing baseline rules and Supabase multilingual helpers cleanly.</li>
          </ul>
        </div>
      </div>

      {/* System Architecture */}
      <div className="feature-card space-y-4">
        <div className="flex items-center gap-2 text-primary font-semibold">
          <Layers className="h-5 w-5" />
          System Architecture
        </div>
        <div className="grid sm:grid-cols-5 gap-3 text-center text-xs">
          {[
            { step: "1", title: "Webcam Input", desc: "640×480 live video stream" },
            { step: "2", title: "MediaPipe Hands", desc: "2 hands × 21 (x,y,z) landmarks" },
            { step: "3", title: "Normalization", desc: "Wrist-relative & scale-invariant 126-dim vector" },
            { step: "4", title: "ML Classifier", desc: "SVM, MLP, or 1D-CNN (FastAPI)" },
            { step: "5", title: "Text & Voice", desc: "De-duplicated text + Speech Synthesis" },
          ].map((item) => (
            <div
              key={item.step}
              className="p-4 rounded-xl bg-secondary/60 border border-primary/15 space-y-1.5"
            >
              <div className="w-7 h-7 mx-auto rounded-full bg-primary text-primary-foreground font-bold flex items-center justify-center">
                {item.step}
              </div>
              <p className="font-semibold text-foreground">{item.title}</p>
              <p className="text-muted-foreground">{item.desc}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Methodology & Algorithms */}
      <div className="feature-card space-y-4">
        <div className="flex items-center gap-2 text-primary font-semibold">
          <Cpu className="h-5 w-5" />
          Machine Learning Algorithms
        </div>
        <div className="grid md:grid-cols-3 gap-4 text-sm">
          <div className="p-4 rounded-xl bg-secondary/50 border border-border/80 space-y-2">
            <h4 className="font-bold text-foreground">1. SVM (RBF Kernel)</h4>
            <p className="text-xs text-muted-foreground leading-relaxed">
              Uses <code>StandardScaler</code> + <code>SVC(kernel="rbf", probability=True)</code>.
              Strong margin-based classifier well suited for compact 126-dimensional hand
              geometry vectors and small-to-medium ISL datasets.
            </p>
          </div>
          <div className="p-4 rounded-xl bg-secondary/50 border border-border/80 space-y-2">
            <h4 className="font-bold text-foreground">2. MLP Neural Network</h4>
            <p className="text-xs text-muted-foreground leading-relaxed">
              Lightweight feedforward network (128 → 64 ReLU hidden units) trained with Adam
              and early stopping via scikit-learn. Learns non-linear finger posture
              combinations efficiently on CPU.
            </p>
          </div>
          <div className="p-4 rounded-xl bg-secondary/50 border border-border/80 space-y-2">
            <h4 className="font-bold text-foreground">3. 1D-CNN Sequence Model</h4>
            <p className="text-xs text-muted-foreground leading-relaxed">
              Compact TensorFlow/Keras 1D Convolutional Network operating on ordered landmark
              sequences (20 frames × 126 features). Designed to capture temporal motion cues
              for dynamic word signs from video datasets.
            </p>
          </div>
        </div>
      </div>

      {/* Technologies Table */}
      <div className="feature-card space-y-3">
        <div className="flex items-center gap-2 text-primary font-semibold">
          <BookOpen className="h-5 w-5" />
          Technologies Used
        </div>
        <div className="divide-y divide-border/70 text-sm">
          {stack.map((row) => (
            <div key={row.area} className="py-2.5 flex flex-col sm:flex-row sm:gap-6">
              <span className="font-semibold text-foreground sm:w-44 shrink-0">
                {row.area}
              </span>
              <span className="text-muted-foreground">{row.items}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Evaluation Methodology & Future Enhancements */}
      <div className="grid md:grid-cols-2 gap-5">
        <div className="feature-card space-y-2.5">
          <div className="flex items-center gap-2 text-primary font-semibold">
            <GitBranch className="h-5 w-5" />
            Leak-Free Evaluation Methodology
          </div>
          <p className="text-sm text-muted-foreground leading-relaxed">
            All three models share the exact same train/test split indices. Whenever signer
            or session metadata exists, <code>GroupShuffleSplit</code> holds out entire
            signers/sessions to prevent data leakage. Frames from the same video are never
            split across train and test. All metrics (Accuracy, Precision, Recall, F1,
            Confusion Matrix, Train/Predict time, Model size) are computed on actual
            held-out predictions.
          </p>
        </div>

        <div className="feature-card space-y-2.5">
          <div className="flex items-center gap-2 text-primary font-semibold">
            <Rocket className="h-5 w-5" />
            Future Enhancements
          </div>
          <ul className="text-sm text-muted-foreground space-y-1.5 list-disc pl-5">
            <li>Continuous sentence-level ISL recognition using BiLSTM/Transformer models.</li>
            <li>Facial expression &amp; body pose cues (non-manual markers in ISL grammar).</li>
            <li>Offline on-device inference via TensorFlow.js / ONNX Runtime Web.</li>
            <li>Expanded multi-signer ISL vocabulary recorded under diverse lighting.</li>
            <li>Two-way Avatar synthesis translating spoken words back into ISL animation.</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
