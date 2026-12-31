import { useState } from "react";
import { Toaster } from "@/components/ui/toaster";
import { Toaster as Sonner } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import { AppLayout } from "@/components/AppLayout";
import { DashboardPage } from "@/pages/DashboardPage";
import { LiveDetectionPage } from "@/pages/LiveDetectionPage";
import { LiveModelComparisonPage } from "@/pages/LiveModelComparisonPage";
import { TextToSpeechPage } from "@/pages/TextToSpeechPage";
import { ModelComparisonPage } from "@/pages/ModelComparisonPage";
import { ModelPerformanceComparisonPage } from "@/pages/ModelPerformanceComparisonPage";
import { DatasetPage } from "@/pages/DatasetPage";
import { ModelsPage } from "@/pages/ModelsPage";
import { AboutPage } from "@/pages/AboutPage";
import Index from "@/pages/Index";
import NotFound from "@/pages/NotFound";

const queryClient = new QueryClient();

const App = () => {
  const [language, setLanguage] = useState("en");
  const [sharedDetectedText, setSharedDetectedText] = useState("");

  return (
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <Toaster />
        <Sonner />
        <BrowserRouter>
          <AppLayout language={language} onLanguageChange={setLanguage}>
            <Routes>
              <Route path="/" element={<DashboardPage />} />
              <Route
                path="/detect"
                element={
                  <LiveDetectionPage
                    language={language}
                    onDetectedTextChange={setSharedDetectedText}
                  />
                }
              />
              <Route
                path="/tts"
                element={
                  <TextToSpeechPage
                    language={language}
                    initialText={sharedDetectedText}
                  />
                }
              />
              <Route path="/comparison" element={<ModelComparisonPage />} />
              <Route path="/live-comparison" element={<LiveModelComparisonPage language={language} />} />
              <Route path="/static-comparison" element={<ModelPerformanceComparisonPage />} />
              <Route path="/dataset" element={<DatasetPage />} />
              <Route path="/models" element={<ModelsPage />} />
              <Route path="/about" element={<AboutPage />} />
              {/* Preserve legacy single-page view */}
              <Route path="/legacy" element={<Index />} />
              <Route path="*" element={<NotFound />} />
            </Routes>
          </AppLayout>
        </BrowserRouter>
      </TooltipProvider>
    </QueryClientProvider>
  );
};

export default App;
