import React, { useEffect, useState } from "react";
import {
  BarChart3,
  Download,
  FileJson,
  FileSpreadsheet,
  FlaskConical,
  FolderOpen,
  Layers,
  Loader2,
  Play,
  RefreshCw,
} from "lucide-react";
import { fetchExperimentResults, resolveAssetUrl, runExperimentCampaign } from "../services/api.js";

const DEFAULT_EXP_PROMPT =
  "A futuristic Moroccan courtyard library at golden hour, intricate zellige geometry, warm volumetric sunlight, architectural photography, 8k, highly detailed";

const CATEGORY_ORDER = ["schedulers", "guidance_scale", "resolution"];

export default function ExperimentsTab({ schedulers, health }) {
  const [availableRuns, setAvailableRuns] = useState([]);
  const [selectedRun, setSelectedRun] = useState(null);
  const [loadingResults, setLoadingResults] = useState(false);
  const [runningCampaign, setRunningCampaign] = useState(false);
  const [error, setError] = useState(null);

  // Campaign launch configuration
  const [prompt, setPrompt] = useState(DEFAULT_EXP_PROMPT);
  const [negativePrompt, setNegativePrompt] = useState(
    "blurry, low quality, distorted, deformed, watermark, text, artifacts"
  );
  const [seed, setSeed] = useState(42);
  const [steps, setSteps] = useState(30);
  const [baseScheduler, setBaseScheduler] = useState("DPM-Solver++");
  const [baseCfg, setBaseCfg] = useState(7.5);
  const [runName, setRunName] = useState("rtx_benchmark");
  const [includeLatent, setIncludeLatent] = useState(true);
  const [showRunForm, setShowRunForm] = useState(false);

  // Metrics filter
  const [metricFilter, setMetricFilter] = useState("all");

  const loadSavedResults = async (runId = null) => {
    setLoadingResults(true);
    setError(null);
    try {
      const data = await fetchExperimentResults(runId);
      setAvailableRuns(data.available_runs || []);
      setSelectedRun(data.selected_run || null);
    } catch (err) {
      setError(err.message || "Impossible de charger les résultats sauvegardés.");
    } finally {
      setLoadingResults(false);
    }
  };

  useEffect(() => {
    loadSavedResults();
  }, []);

  const handleRunCampaign = async (e) => {
    e.preventDefault();
    setRunningCampaign(true);
    setError(null);
    try {
      const created = await runExperimentCampaign({
        prompt: prompt.trim(),
        negative_prompt: negativePrompt.trim(),
        seed: Number(seed),
        num_inference_steps: Number(steps),
        base_scheduler: baseScheduler,
        base_guidance_scale: Number(baseCfg),
        include_latent_evolution: includeLatent,
        run_name: runName.trim() || null,
      });
      setSelectedRun(created);
      setShowRunForm(false);
      await loadSavedResults(created.run_id);
    } catch (err) {
      setError(err.message || "Erreur pendant la campagne expérimentale.");
    } finally {
      setRunningCampaign(false);
    }
  };

  const filteredMetrics = (selectedRun?.all_metrics || []).filter(
    (m) => metricFilter === "all" || m.category === metricFilter
  );

  return (
    <div className="space-y-6">
      {/* Top Toolbar: Load Saved Runs vs Launch New Campaign */}
      <section className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 shadow-xl space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <FlaskConical className="w-4 h-4 text-indigo-400" />
              Module d&apos;Étude Expérimentale Automatisée
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Benchmarks à seed fixe : Schedulers (DDIM, Euler, DPM-Solver++, PNDM) · CFG (3.0, 7.5, 12.0, 16.0) ·
              Résolutions (384×384, 512×512, 768×512) · Espace latent z_t.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {availableRuns.length > 0 && (
              <div className="flex items-center gap-2">
                <FolderOpen className="w-4 h-4 text-slate-400" />
                <select
                  value={selectedRun?.run_id || ""}
                  onChange={(e) => loadSavedResults(e.target.value)}
                  className="rounded-lg bg-slate-950 border border-slate-700 px-3 py-1.5 text-xs text-slate-200 outline-none"
                >
                  {availableRuns.map((run) => (
                    <option key={run.run_id} value={run.run_id}>
                      {run.run_id} (Seed {run.seed} · {run.gpu_name || run.device})
                    </option>
                  ))}
                </select>
              </div>
            )}

            <button
              type="button"
              onClick={() => loadSavedResults(selectedRun?.run_id || null)}
              disabled={loadingResults}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-medium text-slate-200 transition"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loadingResults ? "animate-spin" : ""}`} />
              Charger outputs/
            </button>

            <button
              type="button"
              onClick={() => setShowRunForm((prev) => !prev)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white shadow-md shadow-indigo-600/25 transition"
            >
              <Play className="w-3.5 h-3.5" />
              {showRunForm ? "Masquer le formulaire" : "Nouvelle campagne GPU"}
            </button>
          </div>
        </div>

        {/* Collapsible Campaign Launch Form */}
        {showRunForm && (
          <form onSubmit={handleRunCampaign} className="pt-4 border-t border-slate-800 space-y-4">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1">Prompt de référence</label>
                <textarea
                  rows={2}
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  className="w-full rounded-xl bg-slate-950 border border-slate-700 px-3 py-2 text-xs text-slate-100 outline-none focus:border-indigo-500"
                  required
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1">Negative Prompt</label>
                <textarea
                  rows={2}
                  value={negativePrompt}
                  onChange={(e) => setNegativePrompt(e.target.value)}
                  className="w-full rounded-xl bg-slate-950 border border-slate-700 px-3 py-2 text-xs text-slate-200 outline-none focus:border-indigo-500"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
              <div>
                <label className="block text-[11px] text-slate-400 mb-1">Seed fixe</label>
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value))}
                  className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-slate-100"
                />
              </div>
              <div>
                <label className="block text-[11px] text-slate-400 mb-1">Steps</label>
                <input
                  type="number"
                  min={5}
                  max={100}
                  value={steps}
                  onChange={(e) => setSteps(Number(e.target.value))}
                  className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-slate-100"
                />
              </div>
              <div>
                <label className="block text-[11px] text-slate-400 mb-1">Scheduler de base</label>
                <select
                  value={baseScheduler}
                  onChange={(e) => setBaseScheduler(e.target.value)}
                  className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-100"
                >
                  {schedulers.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.id}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-[11px] text-slate-400 mb-1">CFG de base</label>
                <input
                  type="number"
                  step={0.5}
                  min={1}
                  max={20}
                  value={baseCfg}
                  onChange={(e) => setBaseCfg(Number(e.target.value))}
                  className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-slate-100"
                />
              </div>
              <div>
                <label className="block text-[11px] text-slate-400 mb-1">Nom du run</label>
                <input
                  type="text"
                  value={runName}
                  onChange={(e) => setRunName(e.target.value)}
                  className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-100"
                />
              </div>
              <div className="flex items-end">
                <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer pb-1.5">
                  <input
                    type="checkbox"
                    checked={includeLatent}
                    onChange={(e) => setIncludeLatent(e.target.checked)}
                    className="rounded accent-indigo-500"
                  />
                  Inclure espace latent
                </label>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <p className="text-[11px] text-slate-400">
                Exécute 11 générations + 1 capture latente (recommandé sur GPU CUDA RTX). Périphérique actuel :{" "}
                <strong className="text-slate-200">{health?.gpu_name || health?.device || "inconnu"}</strong>.
              </p>
              <button
                type="submit"
                disabled={runningCampaign}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white transition disabled:opacity-50"
              >
                {runningCampaign ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                {runningCampaign ? "Exécution de la campagne..." : "Lancer les benchmarks"}
              </button>
            </div>
          </form>
        )}

        {error && (
          <div className="p-3 rounded-xl bg-rose-950/60 border border-rose-800/80 text-xs text-rose-200">{error}</div>
        )}
      </section>

      {/* Empty state if no precomputed outputs exist yet */}
      {!loadingResults && !selectedRun && (
        <div className="bg-slate-900/60 border border-dashed border-slate-700 rounded-2xl p-10 text-center space-y-3">
          <FlaskConical className="w-10 h-10 text-slate-500 mx-auto" />
          <h3 className="text-base font-semibold text-slate-200">Aucun résultat expérimental trouvé</h3>
          <p className="text-xs text-slate-400 max-w-xl mx-auto leading-relaxed">
            Aucun fichier <code className="text-slate-200">metrics.json</code> n&apos;est encore présent dans{" "}
            <code className="text-slate-200">backend/outputs/experiments/</code>. En mode binôme, exécutez la campagne
            sur la machine équipée de la RTX 4090 Ti (via le bouton ci-dessus ou{" "}
            <code className="text-indigo-300">python -m app.experiments</code>), puis copiez le dossier{" "}
            <code className="text-slate-200">backend/outputs/</code> sur la machine de développement UI et cliquez sur{" "}
            <strong className="text-slate-200">Charger outputs/</strong>.
          </p>
        </div>
      )}

      {/* Loaded Experiment Dashboard */}
      {selectedRun && (
        <div className="space-y-6">
          {/* Run metadata header */}
          <section className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-sm font-mono font-bold text-indigo-300">{selectedRun.run_id}</span>
                <span className="text-[11px] px-2 py-0.5 rounded-full bg-slate-800 border border-slate-700 text-slate-300">
                  {selectedRun.gpu_name || selectedRun.device}
                </span>
                <span className="text-[11px] px-2 py-0.5 rounded-full bg-slate-800 border border-slate-700 text-slate-300 font-mono">
                  Seed #{selectedRun.seed} · {selectedRun.num_inference_steps} steps
                </span>
              </div>
              <p className="text-xs text-slate-300 max-w-3xl">
                <span className="text-slate-500">Prompt :</span> {selectedRun.prompt}
              </p>
            </div>

            <div className="flex flex-wrap gap-2 shrink-0">
              <a
                href={resolveAssetUrl(selectedRun.metrics_json_url)}
                download={`${selectedRun.run_id}_metrics.json`}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-200 transition"
              >
                <FileJson className="w-3.5 h-3.5 text-amber-400" />
                metrics.json
              </a>
              <a
                href={resolveAssetUrl(selectedRun.metrics_csv_url)}
                download={`${selectedRun.run_id}_metrics.csv`}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-200 transition"
              >
                <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-400" />
                metrics.csv
              </a>
            </div>
          </section>

          {/* Comparative Grids per Category */}
          {CATEGORY_ORDER.map((catKey) => {
            const block = selectedRun.categories?.[catKey];
            if (!block) return null;
            return (
              <section key={catKey} className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 space-y-4">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                  <div>
                    <h3 className="text-base font-semibold text-white">{block.title}</h3>
                    <p className="text-xs text-slate-400">{block.description}</p>
                  </div>
                  {block.grid_image_url && (
                    <a
                      href={resolveAssetUrl(block.grid_image_url)}
                      download={`${selectedRun.run_id}_${catKey}_grid.png`}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-200 transition self-start"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Figure Matplotlib
                    </a>
                  )}
                </div>

                {/* Side-by-side cards */}
                <div
                  className={`grid gap-4 ${
                    block.samples.length === 3
                      ? "grid-cols-1 sm:grid-cols-3"
                      : "grid-cols-1 sm:grid-cols-2 lg:grid-cols-4"
                  }`}
                >
                  {block.samples.map((sample) => (
                    <div
                      key={`${catKey}-${sample.label}`}
                      className="bg-slate-950 border border-slate-800 rounded-xl overflow-hidden flex flex-col"
                    >
                      <div className="bg-slate-900/70 px-3 py-2 flex items-center justify-between border-b border-slate-800">
                        <span className="text-xs font-semibold text-white">{sample.label}</span>
                        <span className="text-[11px] font-mono text-indigo-300">
                          {sample.inference_time_sec.toFixed(2)}s
                        </span>
                      </div>
                      <div className="p-2 flex-1 flex items-center justify-center bg-slate-950">
                        <img
                          src={resolveAssetUrl(sample.image_url)}
                          alt={sample.label}
                          className="w-full h-auto rounded-lg object-contain max-h-72"
                        />
                      </div>
                      <div className="px-3 py-2 bg-slate-900/50 border-t border-slate-800 text-[11px] font-mono text-slate-400 flex items-center justify-between">
                        <span>
                          {sample.width}×{sample.height}
                        </span>
                        <span>
                          VRAM: {sample.vram_peak_mb > 0 ? `${sample.vram_peak_mb.toFixed(0)} MB` : "CPU"}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </section>
            );
          })}

          {/* Latent Space Visualization */}
          {selectedRun.latent_evolution && (
            <section className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div>
                  <h3 className="text-base font-semibold text-white flex items-center gap-2">
                    <Layers className="w-4 h-4 text-sky-400" />
                    Visualisation de l&apos;Espace Latent (z_t) → Décodage Pixels D(z_t)
                  </h3>
                  <p className="text-xs text-slate-400">
                    Compression perceptuelle VAE (facteur f=8) : tenseurs latents 4×64×64 projetés en RGB puis décodés
                    en 512×512.
                  </p>
                </div>
                <a
                  href={resolveAssetUrl(selectedRun.latent_evolution.grid_image_url)}
                  download={`${selectedRun.run_id}_latent_grid.png`}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-200 transition self-start"
                >
                  <Download className="w-3.5 h-3.5" />
                  Grille Latente PNG
                </a>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
                {selectedRun.latent_evolution.snapshots.map((snap) => (
                  <div key={snap.step} className="bg-slate-950 border border-slate-800 rounded-xl p-2 space-y-2">
                    <div className="flex items-center justify-between text-[11px] font-mono text-slate-300">
                      <span>Step {snap.step}</span>
                      <span className="text-slate-500">t={snap.timestep}</span>
                    </div>
                    <div className="relative">
                      <img
                        src={resolveAssetUrl(snap.latent_image_url)}
                        alt={`Latent ${snap.step}`}
                        className="w-full aspect-square object-cover rounded-lg border border-slate-800"
                      />
                      <span className="absolute bottom-1 left-1 text-[10px] px-1.5 py-0.5 rounded bg-slate-950/85 text-amber-300 font-mono">
                        z_t
                      </span>
                    </div>
                    <div className="relative">
                      <img
                        src={resolveAssetUrl(snap.decoded_image_url)}
                        alt={`Decoded ${snap.step}`}
                        className="w-full aspect-square object-cover rounded-lg border border-slate-800"
                      />
                      <span className="absolute bottom-1 left-1 text-[10px] px-1.5 py-0.5 rounded bg-slate-950/85 text-sky-300 font-mono">
                        D(z_t)
                      </span>
                    </div>
                    <div className="text-[10px] font-mono text-slate-400 flex justify-between">
                      <span>μ={snap.latent_mean.toFixed(2)}</span>
                      <span>σ={snap.latent_std.toFixed(2)}</span>
                    </div>
                  </div>
                ))}
              </div>
            </section>
          )}

          {/* Metrics Table */}
          <section className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <h3 className="text-base font-semibold text-white flex items-center gap-2">
                <BarChart3 className="w-4 h-4 text-emerald-400" />
                Tableau Récapitulatif des Métriques
              </h3>
              <div className="flex flex-wrap gap-1.5">
                {[
                  { id: "all", label: "Toutes" },
                  { id: "schedulers", label: "Schedulers" },
                  { id: "guidance_scale", label: "CFG" },
                  { id: "resolution", label: "Résolutions" },
                ].map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setMetricFilter(tab.id)}
                    className={`px-2.5 py-1 rounded-lg text-xs font-medium transition ${
                      metricFilter === tab.id
                        ? "bg-indigo-600 text-white"
                        : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2.5 px-3">Catégorie</th>
                    <th className="py-2.5 px-3">Variante</th>
                    <th className="py-2.5 px-3">Scheduler</th>
                    <th className="py-2.5 px-3">CFG</th>
                    <th className="py-2.5 px-3">Résolution</th>
                    <th className="py-2.5 px-3">Steps</th>
                    <th className="py-2.5 px-3">Temps (s)</th>
                    <th className="py-2.5 px-3">ms / step</th>
                    <th className="py-2.5 px-3">Pic VRAM (MB)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 font-mono">
                  {filteredMetrics.map((row, idx) => (
                    <tr key={`${row.filename}-${idx}`} className="hover:bg-slate-800/40">
                      <td className="py-2.5 px-3 font-sans text-slate-300">{row.category}</td>
                      <td className="py-2.5 px-3 font-sans font-semibold text-white">{row.label}</td>
                      <td className="py-2.5 px-3 text-slate-300">{row.scheduler}</td>
                      <td className="py-2.5 px-3 text-slate-300">{row.guidance_scale.toFixed(1)}</td>
                      <td className="py-2.5 px-3 text-slate-300">
                        {row.width}×{row.height}
                      </td>
                      <td className="py-2.5 px-3 text-slate-300">{row.num_inference_steps}</td>
                      <td className="py-2.5 px-3 text-indigo-300 font-semibold">
                        {row.inference_time_sec.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 text-slate-400">{(row.time_per_step_sec * 1000).toFixed(1)}</td>
                      <td className="py-2.5 px-3 text-emerald-300">
                        {row.vram_peak_mb > 0 ? row.vram_peak_mb.toFixed(1) : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
