import React, { useState } from "react";
import {
  Clock,
  Cpu,
  Dices,
  Download,
  Image as ImageIcon,
  Layers,
  Loader2,
  Sliders,
  Sparkles,
  Wand2,
} from "lucide-react";
import { generateImage, resolveAssetUrl, runLatentEvolution } from "../services/api.js";

const PROMPT_PRESETS = [
  {
    name: "Architecture Marocaine",
    prompt:
      "A futuristic Moroccan courtyard library at golden hour, intricate zellige geometry, warm volumetric sunlight, architectural photography, ultra detailed, 8k",
    negative: "blurry, low quality, distorted, watermark, text, oversaturated, cartoon",
    scheduler: "DPM-Solver++",
    steps: 30,
    cfg: 7.5,
  },
  {
    name: "Paysage Impressionniste",
    prompt:
      "Oil painting of a misty alpine lake at sunrise, soft reflections on calm water, impressionist brushstrokes, Claude Monet style, rich pastel atmosphere",
    negative: "photorealistic, harsh contrast, text, watermark, frame, blurry",
    scheduler: "DDIM",
    steps: 35,
    cfg: 7.5,
  },
  {
    name: "Portrait Cinématique",
    prompt:
      "Cinematic close-up portrait of an astronaut inside an observatory dome, soft rim lighting, 85mm lens, shallow depth of field, realistic skin texture",
    negative: "deformed face, extra fingers, lowres, plastic skin, watermark, text",
    scheduler: "Euler",
    steps: 30,
    cfg: 8.0,
  },
  {
    name: "Sci-Fi Concept Art",
    prompt:
      "Bioluminescent botanical greenhouse floating above clouds, sleek glass domes, dramatic twilight sky, concept art, sharp focus, Greg Rutkowski lighting",
    negative: "blurry, noisy, low quality, flat lighting, watermark, signature",
    scheduler: "PNDM",
    steps: 35,
    cfg: 9.0,
  },
];

const RESOLUTIONS = [
  { label: "384 × 384 (Latent 48×48)", width: 384, height: 384 },
  { label: "512 × 512 (Latent 64×64 — Standard SD)", width: 512, height: 512 },
  { label: "768 × 512 (Latent 96×64 — Paysage)", width: 768, height: 512 },
  { label: "512 × 768 (Latent 64×96 — Portrait)", width: 512, height: 768 },
];

export default function GeneratorTab({ schedulers, health }) {
  const [prompt, setPrompt] = useState(PROMPT_PRESETS[0].prompt);
  const [negativePrompt, setNegativePrompt] = useState(PROMPT_PRESETS[0].negative);
  const [scheduler, setScheduler] = useState("DPM-Solver++");
  const [steps, setSteps] = useState(30);
  const [guidanceScale, setGuidanceScale] = useState(7.5);
  const [resolutionKey, setResolutionKey] = useState("512x512");
  const [seed, setSeed] = useState(42);

  const [loadingGen, setLoadingGen] = useState(false);
  const [loadingLatent, setLoadingLatent] = useState(false);
  const [error, setError] = useState(null);

  const [result, setResult] = useState(null);
  const [latentResult, setLatentResult] = useState(null);
  const [history, setHistory] = useState([]);

  const selectedRes = RESOLUTIONS.find((r) => `${r.width}x${r.height}` === resolutionKey) || RESOLUTIONS[1];
  const activeSchedulerMeta = schedulers.find((s) => s.id === scheduler);

  const applyPreset = (preset) => {
    setPrompt(preset.prompt);
    setNegativePrompt(preset.negative);
    setScheduler(preset.scheduler);
    setSteps(preset.steps);
    setGuidanceScale(preset.cfg);
  };

  const randomizeSeed = () => {
    setSeed(Math.floor(Math.random() * 1_000_000));
  };

  const handleGenerate = async (e) => {
    e.preventDefault();
    if (!prompt.trim()) return;
    setError(null);
    setLoadingGen(true);
    try {
      const data = await generateImage({
        prompt: prompt.trim(),
        negative_prompt: negativePrompt.trim(),
        scheduler,
        num_inference_steps: Number(steps),
        guidance_scale: Number(guidanceScale),
        width: selectedRes.width,
        height: selectedRes.height,
        seed: seed === "" ? null : Number(seed),
      });
      setResult(data);
      setHistory((prev) => [data, ...prev].slice(0, 8));
    } catch (err) {
      setError(err.message || "Échec de la génération.");
    } finally {
      setLoadingGen(false);
    }
  };

  const handleLatentEvolution = async () => {
    if (!prompt.trim()) return;
    setError(null);
    setLoadingLatent(true);
    try {
      const data = await runLatentEvolution({
        prompt: prompt.trim(),
        negative_prompt: negativePrompt.trim(),
        scheduler,
        num_inference_steps: Number(steps),
        guidance_scale: Number(guidanceScale),
        width: selectedRes.width,
        height: selectedRes.height,
        seed: seed === "" ? 42 : Number(seed),
        num_snapshots: 6,
      });
      setLatentResult(data);
    } catch (err) {
      setError(err.message || "Échec de l'analyse latente.");
    } finally {
      setLoadingLatent(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left column: Controls */}
        <form
          onSubmit={handleGenerate}
          className="lg:col-span-5 bg-slate-900/80 border border-slate-800 rounded-2xl p-5 space-y-5 shadow-xl"
        >
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <Sliders className="w-4 h-4 text-indigo-400" />
              Paramètres de Diffusion
            </h2>
            {health?.device === "cpu" && (
              <span className="text-[11px] px-2 py-0.5 rounded bg-amber-950/70 border border-amber-700/50 text-amber-300">
                Mode CPU (lent)
              </span>
            )}
          </div>

          {/* Presets */}
          <div>
            <label className="block text-xs font-medium text-slate-400 mb-2">Presets académiques</label>
            <div className="grid grid-cols-2 gap-2">
              {PROMPT_PRESETS.map((preset) => (
                <button
                  key={preset.name}
                  type="button"
                  onClick={() => applyPreset(preset)}
                  className="text-left px-3 py-2 rounded-lg bg-slate-800/70 hover:bg-slate-800 border border-slate-700/70 hover:border-indigo-500/60 text-xs text-slate-200 transition flex items-center gap-1.5"
                >
                  <Wand2 className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
                  <span className="truncate">{preset.name}</span>
                </button>
              ))}
            </div>
          </div>

          {/* Prompt */}
          <div>
            <label htmlFor="prompt" className="block text-xs font-medium text-slate-300 mb-1.5">
              Prompt textuel (Conditionnement CLIP τ_θ(y))
            </label>
            <textarea
              id="prompt"
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Décrivez l'image à synthétiser..."
              className="w-full rounded-xl bg-slate-950 border border-slate-700 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 outline-none resize-none"
              required
            />
          </div>

          {/* Negative prompt */}
          <div>
            <label htmlFor="neg-prompt" className="block text-xs font-medium text-slate-300 mb-1.5">
              Negative Prompt
            </label>
            <textarea
              id="neg-prompt"
              rows={2}
              value={negativePrompt}
              onChange={(e) => setNegativePrompt(e.target.value)}
              placeholder="Éléments à éviter..."
              className="w-full rounded-xl bg-slate-950 border border-slate-700 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 px-3 py-2 text-xs text-slate-200 placeholder-slate-500 outline-none resize-none"
            />
          </div>

          {/* Scheduler */}
          <div>
            <label htmlFor="scheduler" className="block text-xs font-medium text-slate-300 mb-1.5">
              Scheduler de débruitage
            </label>
            <select
              id="scheduler"
              value={scheduler}
              onChange={(e) => setScheduler(e.target.value)}
              className="w-full rounded-xl bg-slate-950 border border-slate-700 focus:border-indigo-500 px-3 py-2 text-sm text-slate-100 outline-none"
            >
              {schedulers.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.id} — {item.name}
                </option>
              ))}
            </select>
            {activeSchedulerMeta && (
              <p className="mt-1 text-[11px] text-slate-400">{activeSchedulerMeta.description}</p>
            )}
          </div>

          {/* Sliders: Steps & CFG */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-300">Étapes (Steps)</span>
                <span className="font-mono text-indigo-300 font-semibold">{steps}</span>
              </div>
              <input
                type="range"
                min={5}
                max={75}
                step={1}
                value={steps}
                onChange={(e) => setSteps(Number(e.target.value))}
                className="w-full accent-indigo-500"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-300">Guidance Scale (CFG)</span>
                <span className="font-mono text-indigo-300 font-semibold">{guidanceScale.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={1.0}
                max={20.0}
                step={0.5}
                value={guidanceScale}
                onChange={(e) => setGuidanceScale(Number(e.target.value))}
                className="w-full accent-indigo-500"
              />
            </div>
          </div>

          {/* Resolution & Seed */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label htmlFor="resolution" className="block text-xs font-medium text-slate-300 mb-1.5">
                Résolution (Pixels / Latent)
              </label>
              <select
                id="resolution"
                value={resolutionKey}
                onChange={(e) => setResolutionKey(e.target.value)}
                className="w-full rounded-xl bg-slate-950 border border-slate-700 focus:border-indigo-500 px-3 py-2 text-xs text-slate-100 outline-none"
              >
                {RESOLUTIONS.map((res) => (
                  <option key={`${res.width}x${res.height}`} value={`${res.width}x${res.height}`}>
                    {res.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="seed" className="block text-xs font-medium text-slate-300 mb-1.5">
                Seed (Reproductibilité)
              </label>
              <div className="flex gap-2">
                <input
                  id="seed"
                  type="number"
                  min={0}
                  max={2147483647}
                  value={seed}
                  onChange={(e) => setSeed(e.target.value === "" ? "" : Number(e.target.value))}
                  className="w-full rounded-xl bg-slate-950 border border-slate-700 focus:border-indigo-500 px-3 py-2 text-sm font-mono text-slate-100 outline-none"
                />
                <button
                  type="button"
                  onClick={randomizeSeed}
                  className="px-3 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 transition"
                  title="Seed aléatoire"
                >
                  <Dices className="w-4 h-4" />
                </button>
              </div>
            </div>
          </div>

          {error && (
            <div className="p-3 rounded-xl bg-rose-950/60 border border-rose-800/80 text-xs text-rose-200">
              {error}
            </div>
          )}

          {/* Action Buttons */}
          <div className="flex flex-col sm:flex-row gap-2.5 pt-1">
            <button
              type="submit"
              disabled={loadingGen || loadingLatent}
              className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-semibold shadow-lg shadow-indigo-600/25 transition disabled:opacity-50"
            >
              {loadingGen ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
              {loadingGen ? "Génération en cours..." : "Générer l'image"}
            </button>

            <button
              type="button"
              onClick={handleLatentEvolution}
              disabled={loadingGen || loadingLatent}
              className="inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-100 text-sm font-medium transition disabled:opacity-50"
            >
              {loadingLatent ? <Loader2 className="w-4 h-4 animate-spin" /> : <Layers className="w-4 h-4 text-sky-400" />}
              {loadingLatent ? "Extraction z_t..." : "Espace Latent"}
            </button>
          </div>
        </form>

        {/* Right column: Preview & Metrics */}
        <div className="lg:col-span-7 bg-slate-900/80 border border-slate-800 rounded-2xl p-5 flex flex-col justify-between shadow-xl">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <ImageIcon className="w-4 h-4 text-sky-400" />
              Sortie Synthétisée
            </h2>
            {result && (
              <a
                href={resolveAssetUrl(result.image_url)}
                download={result.filename}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/40 text-emerald-300 text-xs font-medium transition"
              >
                <Download className="w-3.5 h-3.5" />
                Télécharger PNG
              </a>
            )}
          </div>

          <div className="flex-1 min-h-[380px] rounded-xl bg-slate-950 border border-slate-800 flex items-center justify-center overflow-hidden relative">
            {loadingGen ? (
              <div className="flex flex-col items-center gap-3 text-slate-400 p-8 text-center">
                <Loader2 className="w-10 h-10 text-indigo-400 animate-spin" />
                <p className="text-sm font-medium text-slate-200">Débruitage dans l&apos;espace latent en cours...</p>
                <p className="text-xs text-slate-500">
                  {scheduler} · {steps} étapes · CFG {guidanceScale} · {selectedRes.width}×{selectedRes.height}
                </p>
              </div>
            ) : result ? (
              <img
                src={resolveAssetUrl(result.image_url)}
                alt={result.prompt}
                className="max-h-[540px] w-auto object-contain"
              />
            ) : (
              <div className="text-center p-8 max-w-md space-y-2">
                <div className="w-12 h-12 rounded-2xl bg-slate-900 border border-slate-800 flex items-center justify-center mx-auto">
                  <Sparkles className="w-6 h-6 text-slate-500" />
                </div>
                <p className="text-sm font-medium text-slate-300">Aucune image générée pour le moment</p>
                <p className="text-xs text-slate-500">
                  Configurez un prompt et cliquez sur <strong className="text-slate-300">Générer l&apos;image</strong>, ou
                  rendez-vous dans l&apos;onglet <strong className="text-slate-300">Étude Expérimentale</strong> pour
                  charger des résultats pré-calculés sur RTX 4090 Ti.
                </p>
              </div>
            )}
          </div>

          {/* Metrics bar */}
          {result && (
            <div className="mt-4 grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="bg-slate-950/90 border border-slate-800 rounded-xl p-3">
                <div className="text-[11px] text-slate-400 flex items-center gap-1">
                  <Clock className="w-3 h-3 text-indigo-400" /> Latence totale
                </div>
                <div className="text-sm font-mono font-semibold text-white mt-0.5">
                  {result.inference_time_sec.toFixed(2)} s
                </div>
                <div className="text-[10px] text-slate-500 font-mono">
                  {(result.time_per_step_sec * 1000).toFixed(0)} ms / step
                </div>
              </div>

              <div className="bg-slate-950/90 border border-slate-800 rounded-xl p-3">
                <div className="text-[11px] text-slate-400 flex items-center gap-1">
                  <Cpu className="w-3 h-3 text-emerald-400" /> Pic VRAM
                </div>
                <div className="text-sm font-mono font-semibold text-white mt-0.5">
                  {result.vram_peak_mb > 0 ? `${result.vram_peak_mb.toFixed(0)} MB` : "CPU"}
                </div>
                <div className="text-[10px] text-slate-500 font-mono uppercase">{result.device}</div>
              </div>

              <div className="bg-slate-950/90 border border-slate-800 rounded-xl p-3">
                <div className="text-[11px] text-slate-400">Configuration</div>
                <div className="text-sm font-semibold text-white mt-0.5 truncate">{result.scheduler}</div>
                <div className="text-[10px] text-slate-500 font-mono">
                  CFG {result.guidance_scale} · {result.num_inference_steps} steps
                </div>
              </div>

              <div className="bg-slate-950/90 border border-slate-800 rounded-xl p-3">
                <div className="text-[11px] text-slate-400">Résolution & Seed</div>
                <div className="text-sm font-mono font-semibold text-white mt-0.5">
                  {result.width}×{result.height}
                </div>
                <div className="text-[10px] text-slate-500 font-mono">Seed #{result.seed}</div>
              </div>
            </div>
          )}

          {/* Recent history */}
          {history.length > 1 && (
            <div className="mt-4 pt-4 border-t border-slate-800">
              <div className="text-xs font-medium text-slate-400 mb-2">Historique de la session</div>
              <div className="flex gap-2 overflow-x-auto pb-1">
                {history.map((item) => (
                  <button
                    key={item.filename}
                    type="button"
                    onClick={() => setResult(item)}
                    className={`shrink-0 rounded-lg overflow-hidden border-2 transition ${
                      result?.filename === item.filename
                        ? "border-indigo-500"
                        : "border-slate-800 hover:border-slate-600"
                    }`}
                  >
                    <img
                      src={resolveAssetUrl(item.image_url)}
                      alt={item.filename}
                      className="w-16 h-16 object-cover"
                    />
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Inline Latent Evolution Output when triggered from Generator */}
      {latentResult && (
        <section className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 space-y-4 shadow-xl">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-white flex items-center gap-2">
                <Layers className="w-4 h-4 text-sky-400" />
                Trajectoire de Débruitage : Espace Latent (z_t) → Décodage VAE D(z_t)
              </h3>
              <p className="text-xs text-slate-400">
                Scheduler {latentResult.scheduler} · {latentResult.num_inference_steps} étapes · Seed #{latentResult.seed} ·{" "}
                {latentResult.inference_time_sec.toFixed(2)}s
              </p>
            </div>
            <a
              href={resolveAssetUrl(latentResult.grid_image_url)}
              download={`${latentResult.run_id}_grid.png`}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-200 transition self-start"
            >
              <Download className="w-3.5 h-3.5" />
              Télécharger la grille Matplotlib
            </a>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
            {latentResult.snapshots.map((snap) => (
              <div key={snap.step} className="bg-slate-950 border border-slate-800 rounded-xl p-2 space-y-2">
                <div className="flex items-center justify-between text-[11px] font-mono text-slate-300">
                  <span>Step {snap.step}</span>
                  <span className="text-slate-500">t={snap.timestep}</span>
                </div>
                <div className="space-y-1.5">
                  <div className="relative">
                    <img
                      src={resolveAssetUrl(snap.latent_image_url)}
                      alt={`Latent step ${snap.step}`}
                      className="w-full aspect-square object-cover rounded-lg border border-slate-800"
                    />
                    <span className="absolute bottom-1 left-1 text-[10px] px-1.5 py-0.5 rounded bg-slate-950/85 text-amber-300 font-mono">
                      z_t
                    </span>
                  </div>
                  <div className="relative">
                    <img
                      src={resolveAssetUrl(snap.decoded_image_url)}
                      alt={`Decoded step ${snap.step}`}
                      className="w-full aspect-square object-cover rounded-lg border border-slate-800"
                    />
                    <span className="absolute bottom-1 left-1 text-[10px] px-1.5 py-0.5 rounded bg-slate-950/85 text-sky-300 font-mono">
                      D(z_t)
                    </span>
                  </div>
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
    </div>
  );
}
