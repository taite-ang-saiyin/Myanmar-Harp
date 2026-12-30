import { lazy, Suspense } from "react";
import { Toaster } from "@/components/ui/toaster";
import { Toaster as Sonner } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import Home from "./pages/Home";
import "./motion.css";
import NotFound from "./pages/NotFound";
import { useGlassControls } from "./hooks/useGlassControls";

const Analyzer = lazy(() => import("./pages/Index"));
const GroundTruth = lazy(() => import("./pages/GroundTruth"));
const queryClient = new QueryClient();

const App = () => {
  useGlassControls();
  return (
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <Toaster />
        <Sonner />
        <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
          <Suspense fallback={<p role="status" className="grid min-h-svh place-items-center">Loading workspace…</p>}>
            <Routes>
              <Route path="/" element={<Home />} />
              <Route path="/analyzer" element={<Analyzer />} />
              <Route path="/ground-truth" element={<GroundTruth />} />
              <Route path="*" element={<NotFound />} />
            </Routes>
          </Suspense>
        </BrowserRouter>
      </TooltipProvider>
    </QueryClientProvider>
  );
};

export default App;
