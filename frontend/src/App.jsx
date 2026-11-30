import React, { useEffect, useState } from "react";
import { Cpu, FlaskConical, GitCompare, RefreshCw, Sparkles, Wifi, WifiOff } from "lucide-react";
import GeneratorTab from "./components/GeneratorTab.jsx";
import ExperimentsTab from "./components/ExperimentsTab.jsx";
import LoraTab from "./components/LoraTab.jsx";
import { fetchHealth, fetchSchedulers } from "./services/api.js";

const DEFAULT_SCHEDULERS = [
  {
    id: "DDIM",
    name: "DDIM (Denoising Diffusion Implicit Models)",
    class_name: "DDIMScheduler",
    description: "Échantillonneur déterministe non-Markovien (Song et al., 2021).",
    recommended_steps: 30,
  },
  {
    id: "Euler",
    name: "Euler Discrete",
    class_name: "EulerDiscreteScheduler",
    description: "Intégrateur ODE d'Euler d'ordre 1.",
    recommended_steps: 30,
  },
  {
    id: "DPM-Solver++",
    name: "DPM-Solver++ (2M)",
    class_name: "DPMSolverMultistepScheduler",
    description: "Solveur ODE multi-étapes haute précision.",
    recommended_steps: 25,
  },
  {
    id: "PNDM",
    name: "PNDM (Pseudo Numerical Methods)",
    class_name: "PNDMScheduler",
    description: "Méthode pseudo-numérique multi-étapes.",
    recommended_steps: 35,
  },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("generator");
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(null);
  const [schedulers, setSchedulers] = useState(DEFAULT_SCHEDULERS);
  const [refreshingHealth, setRefreshingHealth] = useState(false);

  const loadSystemStatus = async () => {
    setRefreshingHealth(true);
    try {
      const [healthData, schedData] = await Promise.all([fetchHealth(), fetchSchedulers()]);
      setHealth(healthData);
      setHealthError(null);
      if (schedData?.schedulers?.length) {
        setSchedulers(schedData.schedulers);
      }
    } catch (err) {
      setHealthError(err.message || "Backend inaccessible");
    } finally {
      setRefreshingHealth(false);
    }
  };

  useEffect(() => {
    loadSystemStatus();
  }, []);

  const isCuda = health?.device === "cuda";

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Header */}
      <header className="border-b border-slate-800/80 bg-slate-900/70 backdrop-blur sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className="h-10 w-10 rounded-xl bg-gradient-to-br from-indigo-500 via-sky-500 to-emerald-400 flex items-center justify-center shadow-lg shadow-indigo-500/20 shrink-0">
              <Sparkles className="w-5 h-5 text-slate-950" />
            </div>
            <div>
              <h1 className="text-lg sm:text-xl font-bold tracking-tight text-white">
                LDM Studio — Prompt → Image & Étude Expérimentale
              </h1>
              <p className="text-xs sm:text-sm text-slate-400">
                High-Resolution Image Synthesis with Latent Diffusion Models (Rombach et al., CVPR 2022)
              </p>
            </div>
          </div>

          {/* System status pill */}
          <div className="flex flex-wrap items-center gap-2">
            {health ? (
              <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-800/90 border border-slate-700 text-xs">
                <Wifi className="w-3.5 h-3.5 text-emerald-400" />
                <span className={isCuda ? "text-emerald-300 font-semibold" : "text-amber-300 font-semibold"}>
                  {isCuda ? `CUDA (${health.gpu_name || "GPU"})` : "CPU Fallback"}
                </span>
                <span className="text-slate-500">|</span>
                <span className="font-mono text-slate-300">{health.dtype}</span>
                <span className="text-slate-500 hidden sm:inline">|</span>
                <span className="text-slate-400 hidden sm:inline truncate max-w-[190px]" title={health.model_id}>
                  {health.model_id}
                </span>
              </div>
            ) : (
              <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-rose-950/60 border border-rose-800/70 text-xs text-rose-300">
                <WifiOff className="w-3.5 h-3.5" />
                <span>{healthError || "Connexion au backend..."}</span>
              </div>
            )}

            <button
              type="button"
              onClick={loadSystemStatus}
              disabled={refreshingHealth}
              className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-300 transition disabled:opacity-50"
              title="Rafraîchir l'état du backend"
            >
              <RefreshCw className={`w-4 h-4 ${refreshingHealth ? "animate-spin" : ""}`} />
            </button>
          </div>
        </div>

        {/* Tab Navigation */}
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-wrap gap-2 pb-3">
          <button
            type="button"
            onClick={() => setActiveTab("generator")}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition ${
              activeTab === "generator"
                ? "bg-indigo-600 text-white shadow-md shadow-indigo-600/25"
                : "bg-slate-800/70 text-slate-300 hover:bg-slate-800 hover:text-white"
            }`}
          >
            <Sparkles className="w-4 h-4" />
            Générateur Prompt → Image
          </button>

          <button
            type="button"
            onClick={() => setActiveTab("experiments")}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition ${
              activeTab === "experiments"
                ? "bg-indigo-600 text-white shadow-md shadow-indigo-600/25"
                : "bg-slate-800/70 text-slate-300 hover:bg-slate-800 hover:text-white"
            }`}
          >
            <FlaskConical className="w-4 h-4" />
            Étude Expérimentale & Espace Latent
          </button>

          <button
            type="button"
            onClick={() => setActiveTab("lora")}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition ${
              activeTab === "lora"
                ? "bg-indigo-600 text-white shadow-md shadow-indigo-600/25"
                : "bg-slate-800/70 text-slate-300 hover:bg-slate-800 hover:text-white"
            }`}
          >
            <GitCompare className="w-4 h-4" />
            Fine-tuning LoRA (Avant / Après)
          </button>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6">
        {activeTab === "generator" && <GeneratorTab schedulers={schedulers} health={health} />}
        {activeTab === "experiments" && <ExperimentsTab schedulers={schedulers} health={health} />}
        {activeTab === "lora" && <LoraTab schedulers={schedulers} health={health} />}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800/80 py-4 text-center text-xs text-slate-500">
        <div className="max-w-7xl mx-auto px-4 flex flex-col sm:flex-row items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5 text-slate-400" />
            Projet Master Traitement d&apos;Image — Architecture Latent Diffusion (VAE f=8 · UNet · CLIP)
          </span>
          <span>
            Mode binôme : résultats partageables dans <code className="text-slate-300">backend/outputs/</code>
          </span>
        </div>
      </footer>
    </div>
  );
}
