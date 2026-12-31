import { ReactNode, useEffect, useState } from "react";
import { NavLink, useLocation } from "react-router-dom";
import {
  LayoutDashboard,
  Camera,
  Volume2,
  BarChart3,
  GitCompare,
  Scale,
  Database,
  Cpu,
  Info,
  Hand,
  Menu,
  X,
  Wifi,
  WifiOff,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { LanguageSelector } from "@/components/LanguageSelector";
import { api } from "@/lib/api";

interface AppLayoutProps {
  children: ReactNode;
  language: string;
  onLanguageChange: (lang: string) => void;
}

const NAV_ITEMS = [
  { to: "/", label: "Home Dashboard", icon: LayoutDashboard },
  { to: "/detect", label: "Live Sign Detection", icon: Camera },
  { to: "/live-comparison", label: "Live Model Comparison", icon: GitCompare },
  { to: "/tts", label: "Text to Speech", icon: Volume2 },
  { to: "/comparison", label: "Model Comparison", icon: BarChart3 },
  { to: "/static-comparison", label: "Model Performance Comparison", icon: Scale },
  { to: "/dataset", label: "Dataset Info", icon: Database },
  { to: "/models", label: "Model Management", icon: Cpu },
  { to: "/about", label: "About Project", icon: Info },
];

export function AppLayout({ children, language, onLanguageChange }: AppLayoutProps) {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [activeModel, setActiveModel] = useState<string>("");
  const location = useLocation();

  useEffect(() => {
    let cancelled = false;
    const check = async () => {
      try {
        const res = await api.getHealth();
        if (!cancelled) {
          setBackendOnline(true);
          setActiveModel(res.active_model);
        }
      } catch {
        if (!cancelled) {
          setBackendOnline(false);
          setActiveModel("rule_based");
        }
      }
    };
    check();
    const timer = setInterval(check, 15000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    setSidebarOpen(false);
  }, [location.pathname]);

  const currentNav =
    NAV_ITEMS.find((n) => n.to === location.pathname) || NAV_ITEMS[0];

  return (
    <div className="min-h-screen bg-background flex">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      {/* Mobile overlay */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-40 bg-foreground/20 backdrop-blur-sm lg:hidden"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Sidebar */}
      <aside
        className={cn(
          "fixed inset-y-0 left-0 z-50 w-72 bg-sidebar border-r border-sidebar-border flex flex-col transition-transform duration-200 lg:translate-x-0 lg:static lg:shrink-0",
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        )}
      >
        <div className="h-20 px-6 flex items-center justify-between border-b border-sidebar-border">
          <NavLink to="/" className="flex items-center gap-3">
            <div className="p-2.5 rounded-xl bg-primary text-primary-foreground shadow-sm">
              <Hand className="h-6 w-6" aria-hidden="true" />
            </div>
            <div>
              <p className="text-lg font-bold gradient-text leading-tight">SignSync</p>
              <p className="text-[11px] font-medium text-muted-foreground">
                ISL to Voice AI
              </p>
            </div>
          </NavLink>
          <Button
            variant="ghost"
            size="icon"
            className="lg:hidden"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close navigation menu"
          >
            <X className="h-5 w-5" />
          </Button>
        </div>

        <nav className="flex-1 p-4 space-y-1.5 overflow-y-auto" aria-label="Primary navigation">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => {
            const isActive =
              to === "/" ? location.pathname === "/" : location.pathname.startsWith(to);
            return (
              <NavLink
                key={to}
                to={to}
                className={cn(
                  "flex items-center gap-3 px-4 py-3 rounded-xl text-sm font-medium transition-all",
                  isActive
                    ? "bg-primary text-primary-foreground shadow-sm"
                    : "text-sidebar-foreground hover:bg-sidebar-accent hover:text-sidebar-accent-foreground"
                )}
              >
                <Icon className="h-4.5 w-4.5 shrink-0" aria-hidden="true" />
                <span>{label}</span>
              </NavLink>
            );
          })}
        </nav>

        {/* Backend status footer card */}
        <div className="p-4 border-t border-sidebar-border">
          <div className="p-3.5 rounded-xl bg-card border border-border space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-foreground">ML Backend</span>
              {backendOnline ? (
                <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-success bg-success/10 px-2 py-0.5 rounded-full">
                  <Wifi className="h-3 w-3" /> Online
                </span>
              ) : backendOnline === false ? (
                <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-destructive bg-destructive/10 px-2 py-0.5 rounded-full">
                  <WifiOff className="h-3 w-3" /> Offline
                </span>
              ) : (
                <span className="text-[11px] text-muted-foreground">Checking...</span>
              )}
            </div>
            <p className="text-[11px] text-muted-foreground leading-relaxed">
              Active model:{" "}
              <span className="font-semibold text-foreground uppercase">
                {activeModel === "rule_based" ? "Rule Baseline" : activeModel || "—"}
              </span>
            </p>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="sticky top-0 z-30 h-20 border-b border-border bg-background/90 backdrop-blur-md px-4 sm:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <Button
              variant="ghost"
              size="icon"
              className="lg:hidden shrink-0"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation menu"
            >
              <Menu className="h-5 w-5" />
            </Button>
            <div className="truncate">
              <h1 className="text-lg sm:text-xl font-bold text-foreground truncate">
                {currentNav.label}
              </h1>
              <p className="text-xs text-muted-foreground hidden sm:block">
                Real-Time Sign Language to Voice Translation System
              </p>
            </div>
          </div>

          <LanguageSelector value={language} onChange={onLanguageChange} />
        </header>

        <main id="main-content" className="flex-1 p-4 sm:p-6 lg:p-8 max-w-7xl w-full mx-auto">
          {children}
        </main>

        <footer className="border-t border-border py-5 px-6 text-center bg-sidebar/50">
          <p className="text-xs text-muted-foreground">
            SignSync: A Real-Time Sign Recognition and Communication System Using Landmark-Based Machine Learning
          </p>
        </footer>
      </div>
    </div>
  );
}
