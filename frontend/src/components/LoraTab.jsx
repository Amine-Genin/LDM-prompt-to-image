import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  Clock,
  Cpu,
  Dices,
  Download,
  GitCompare,
  Layers,
  Loader2,
  RefreshCw,
  Sliders,
  Sparkles,
} from "lucide-react";
import {
  compareLora,
  fetchLoraModels,
  fetchLoraTrainingMetrics,
  resolveAssetUrl,
} from "../services/api.js";

const DEFAULT_LORA_PROMPT =
  "a photo of <sks> moroccan zellige geometric mosaic courtyard arch at golden hour, architectural photography, highly detailed";

const RESOLUTIONS = [
  { label: "384 × 384", width: 384, height: 384 },
  { label: "512 × 512 (Recommandé LoRA)", width: 512, height: 512 },
  { label: "768 × 512", width: 768, height: 512 },
];

function LossChartSvg({ history }) {
  const chartData = useMemo(() => {
    if (!history || history.length < 2) return null;

    const width = 760;
    const height = 240;
    const padLeft = 52;
    const padRight = 18;
    const padTop = 18;
    const padBottom = 34;

    const steps = history.map((d) => d.step);
    const allLoss = history.flatMap((d) => [d.loss, d.smoothed_loss]);
    const minStep = Math.min(...steps);
    const maxStep = Math.max(...steps);
    const minLoss = Math.min(...allLoss);
    const maxLoss = Math.max(...allLoss);
    const lossSpan = Math.max(maxLoss - minLoss, 1e-4);
    const stepSpan = Math.max(maxStep - minStep, 1);

    const xOf = (s) => padLeft + ((s - minStep) / stepSpan) * (width - padLeft - padRight);
    const yOf = (v) => padTop + (1 - (v - minLoss) / lossSpan) * (height - padTop - padBottom);

    const rawPoints = history.map((d) => `${xOf(d.step).toFixed(1)},${yOf(d.loss).toFixed(1)}`).join(" ");
    const smoothPoints = history.map((d) => `${xOf(d.step).toFixed(1)},${yOf(d.smoothed_loss).toFixed(1)}`).join(" ");

    const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => {
      const val = minLoss + t * lossSpan;
      return { val, y: yOf(val) };
    });

    const xTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => {
      const val = Math.round(minStep + t * stepSpan);
      return { val, x: xOf(val) };
    });

    return { width, height, padLeft, padRight, padTop, padBottom, rawPoints, smoothPoints, yTicks, xTicks };
  }, [history]);

  if (!chartData) {
    return (
      <div className="h-48 flex items-center justify-center text-xs text-slate-500">
        Historique insuffisant pour tracer la courbe de loss.
      </div>
    );
  }

  return (
    <div className="w-full overflow-x-auto">
      <svg
        viewBox={`0 0 ${chartData.width} ${chartData.height}`}
        className="w-full h-auto min-w-[520px] rounded-xl bg-slate-950 border border-slate-800"
        role="img"
        aria-label="Courbe d'évolution de la loss d'entraînement LoRA"
      >
        {/* Horizontal grid lines & Y ticks */}
        {chartData.yTicks.map((tick, idx) => (
          <g key={idx}>
            <line
              x1={chartData.padLeft}
              y1={tick.y}
              x2={chartData.width - chartData.padRight}
              y2={tick.y}
              stroke="#1e293b"
              strokeDasharray="3 3"
            />
            <text
              x={chartData.padLeft - 8}
              y={tick.y + 3}
              textAnchor="end"
              fill="#94a3b8"
              fontSize="10"
              fontFamily="monospace"
            >
              {tick.val.toFixed(3)}
            </text>
          </g>
        ))}

        {/* X ticks */}
        {chartData.xTicks.map((tick, idx) => (
          <text
            key={idx}
            x={tick.x}
            y={chartData.height - 10}
            textAnchor="middle"
            fill="#94a3b8"
            fontSize="10"
            fontFamily="monospace"
          >
            {tick.val}
          </text>
        ))}

        {/* Raw MSE loss */}
        <polyline fill="none" stroke="#38bdf8" strokeOpacity="0.35" strokeWidth="1.5" points={chartData.rawPoints} />

        {/* EMA Smoothed loss */}
        <polyline fill="none" stroke="#818cf8" strokeWidth="2.5" points={chartData.smoothPoints} />
      </svg>

      <div className="flex items-center justify-end gap-4 mt-2 text-[11px] text-slate-400">
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-0.5 bg-sky-400/60 inline-block" /> Loss brute (MSE)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-0.5 bg-indigo-400 inline-block" /> Moyenne mobile (EMA)
        </span>
      </div>
    </div>
  );
}

export default function LoraTab({ schedulers, health }) {
  const [loraModels, setLoraModels] = useState([]);
  const [selectedLora, setSelectedLora] = useState("");
  const [loraScale, setLoraScale] = useState(0.85);

  const [prompt, setPrompt] = useState(DEFAULT_LORA_PROMPT);
  const [negativePrompt, setNegativePrompt] = useState(
    "blurry, low quality, distorted, deformed, watermark, text, oversaturated"
  );
  const [scheduler, setScheduler] = useState("DPM-Solver++");
  const [steps, setSteps] = useState(30);
  const [guidanceScale, setGuidanceScale] = useState(7.5);
  const [resolutionKey, setResolutionKey] = useState("512x512");
  const [seed, setSeed] = useState(42);

  const [loadingModels, setLoadingModels] = useState(false);
  const [loadingMetrics, setLoadingMetrics] = useState(false);
  const [runningCompare, setRunningCompare] = useState(false);
  const [error, setError] = useState(null);

  const [metrics, setMetrics] = useState(null);
  const [metricsWarning, setMetricsWarning] = useState(null);
  const [comparison, setComparison] = useState(null);

  const selectedRes = RESOLUTIONS.find((r) => `${r.width}x${r.height}` === resolutionKey) || RESOLUTIONS[1];

  const loadModels = async () => {
    setLoadingModels(true);
    setError(null);
    try {
      const data = await fetchLoraModels();
      const list = data.models || [];
      setLoraModels(list);
      if (list.length > 0 && !list.some((m) => m.name === selectedLora)) {
        setSelectedLora(list[0].name);
      } else if (list.length === 0) {
        setSelectedLora("");
        setMetrics(null);
      }
    } catch (err) {
      setError(err.message || "Impossible de lister les poids LoRA.");
    } finally {
      setLoadingModels(false);
    }
  };

  useEffect(() => {
    loadModels();
  }, []);

  useEffect(() => {
    if (!selectedLora) {
      setMetrics(null);
      setMetricsWarning(null);
      return;
    }
    let cancelled = false;
    const loadMetrics = async () => {
      setLoadingMetrics(true);
      setMetricsWarning(null);
      try {
        const data = await fetchLoraTrainingMetrics(selectedLora);
        if (!cancelled) setMetrics(data);
      } catch (err) {
        if (!cancelled) {
          setMetrics(null);
          setMetricsWarning(err.message || "Aucun fichier training_loss.json trouvé pour cet adaptateur.");
        }
      } finally {
        if (!cancelled) setLoadingMetrics(false);
      }
    };
    loadMetrics();
    return () => {
      cancelled = true;
    };
  }, [selectedLora]);

  const handleCompare = async (e) => {
    e.preventDefault();
    if (!selectedLora) {
      setError("Sélectionnez un adaptateur LoRA entraîné avant de lancer la comparaison.");
      return;
    }
    setError(null);
    setRunningCompare(true);
    try {
      const res = await compareLora({
        lora_name: selectedLora,
        lora_scale: Number(loraScale),
        prompt: prompt.trim(),
        negative_prompt: negativePrompt.trim(),
        scheduler,
        num_inference_steps: Number(steps),
        guidance_scale: Number(guidanceScale),
        width: selectedRes.width,
        height: selectedRes.height,
        seed: Number(seed),
      });
      setComparison(res);
    } catch (err) {
      setError(err.message || "Échec de la comparaison Avant / Après LoRA.");
    } finally {
      setRunningCompare(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Top configuration & Avant/Après launcher */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <form
          onSubmit={handleCompare}
          className="lg:col-span-5 bg-slate-900/80 border border-slate-800 rounded-2xl p-5 space-y-4 shadow-xl"
        >
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <Sliders className="w-4 h-4 text-indigo-400" />
              Paramètres LoRA (Avant / Après)
            </h2>
            <button
              type="button"
              onClick={loadModels}
              disabled={loadingModels}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-300 transition"
              title="Rafraîchir backend/lora_weights/"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loadingModels ? "animate-spin" : ""}`} />
              Rafraîchir
            </button>
          </div>

          {/* LoRA Adapter Selector */}
          <div>
            <label htmlFor="lora-select" className="block text-xs font-medium text-slate-300 mb-1.5">
              Adaptateur LoRA entraîné (<code className="text-slate-400">backend/lora_weights/</code>)
            </label>
            {loraModels.length > 0 ? (
              <select
                id="lora-select"
                value={selectedLora}
                onChange={(e) => setSelectedLora(e.target.value)}
                className="w-full rounded-xl bg-slate-950 border border-slate-700 focus:border-indigo-500 px-3 py-2 text-sm text-slate-100 outline-none"
              >
                {loraModels.map((m) => (
                  <option key={m.name} value={m.name}>
                    {m.name} {m.rank ? `(r=${m.rank}, ${m.max_train_steps || "?"} steps)` : ""}
                  </option>
                ))}
              </select>
            ) : (
              <div className="p-3 rounded-xl bg-slate-950 border border-dashed border-slate-700 text-xs text-slate-400 leading-relaxed">
                Aucun adaptateur LoRA détecté dans <code className="text-slate-200">backend/lora_weights/</code>.
                Entraînez un adaptateur sur la RTX 4090 Ti via{" "}
                <code className="text-indigo-300">python -m app.lora_trainer</code> puis copiez le dossier généré ici.
              </div>
            )}
          </div>

          {/* LoRA Scale Slider */}
          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Intensité LoRA (lora_scale)</span>
              <span className="font-mono text-indigo-300 font-semibold">{loraScale.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.0}
              max={1.0}
              step={0.05}
              value={loraScale}
              onChange={(e) => setLoraScale(Number(e.target.value))}
              className="w-full accent-indigo-500"
            />
            <div className="flex justify-between text-[10px] text-slate-500 font-mono">
              <span>0.00 (Base)</span>
              <span>0.50 (Hybride)</span>
              <span>1.00 (Spécialisé)</span>
            </div>
          </div>

          {/* Prompt */}
          <div>
            <label htmlFor="lora-prompt" className="block text-xs font-medium text-slate-300 mb-1.5">
              Prompt de test (incluez votre token domaine ex. <code className="text-indigo-300">&lt;sks&gt;</code>)
            </label>
            <textarea
              id="lora-prompt"
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="w-full rounded-xl bg-slate-950 border border-slate-700 focus:border-indigo-500 px-3 py-2 text-sm text-slate-100 outline-none resize-none"
              required
            />
          </div>

          <div>
            <label htmlFor="lora-neg-prompt" className="block text-xs font-medium text-slate-300 mb-1.5">
              Negative Prompt
            </label>
            <textarea
              id="lora-neg-prompt"
              rows={2}
              value={negativePrompt}
              onChange={(e) => setNegativePrompt(e.target.value)}
              className="w-full rounded-xl bg-slate-950 border border-slate-700 focus:border-indigo-500 px-3 py-2 text-xs text-slate-200 outline-none resize-none"
            />
          </div>

          {/* Scheduler, Steps, CFG */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Scheduler</label>
              <select
                value={scheduler}
                onChange={(e) => setScheduler(e.target.value)}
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
              <label className="block text-[11px] text-slate-400 mb-1">CFG</label>
              <input
                type="number"
                step={0.5}
                min={1}
                max={20}
                value={guidanceScale}
                onChange={(e) => setGuidanceScale(Number(e.target.value))}
                className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-slate-100"
              />
            </div>
          </div>

          {/* Resolution & Fixed Seed */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Résolution</label>
              <select
                value={resolutionKey}
                onChange={(e) => setResolutionKey(e.target.value)}
                className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-100"
              >
                {RESOLUTIONS.map((r) => (
                  <option key={`${r.width}x${r.height}`} value={`${r.width}x${r.height}`}>
                    {r.label}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Seed fixe (identique Avant/Après)</label>
              <div className="flex gap-2">
                <input
                  type="number"
                  min={0}
                  max={2147483647}
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value))}
                  className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-slate-100"
                />
                <button
                  type="button"
                  onClick={() => setSeed(Math.floor(Math.random() * 1_000_000))}
                  className="px-2.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200"
                  title="Seed aléatoire"
                >
                  <Dices className="w-4 h-4" />
                </button>
              </div>
            </div>
          </div>

          {error && (
            <div className="p-3 rounded-xl bg-rose-950/60 border border-rose-800/80 text-xs text-rose-200">{error}</div>
          )}

          <button
            type="submit"
            disabled={runningCompare || !selectedLora}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-semibold shadow-lg shadow-indigo-600/25 transition disabled:opacity-50"
          >
            {runningCompare ? <Loader2 className="w-4 h-4 animate-spin" /> : <GitCompare className="w-4 h-4" />}
            {runningCompare ? "Génération Avant / Après..." : "Comparer Avant / Après LoRA"}
          </button>
        </form>

        {/* Right column: Side-by-side Avant / Après Display */}
        <div className="lg:col-span-7 bg-slate-900/80 border border-slate-800 rounded-2xl p-5 flex flex-col justify-between shadow-xl">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <div>
              <h2 className="text-base font-semibold text-white flex items-center gap-2">
                <GitCompare className="w-4 h-4 text-sky-400" />
                Comparaison Visuelle : Avant vs. Après Spécialisation
              </h2>
              <p className="text-xs text-slate-400">
                Prompt et seed rigoureusement identiques pour isoler l&apos;apport de l&apos;adaptateur LoRA.
              </p>
            </div>
            {comparison && (
              <a
                href={resolveAssetUrl(comparison.comparison_grid_url)}
                download={`${comparison.comparison_id}_avant_apres.png`}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/40 text-emerald-300 text-xs font-medium transition"
              >
                <Download className="w-3.5 h-3.5" />
                Figure Avant/Après
              </a>
            )}
          </div>

          {runningCompare ? (
            <div className="flex-1 min-h-[380px] rounded-xl bg-slate-950 border border-slate-800 flex flex-col items-center justify-center gap-3 p-8 text-center">
              <Loader2 className="w-10 h-10 text-indigo-400 animate-spin" />
              <p className="text-sm font-medium text-slate-200">
                Inférence du modèle de base puis de l&apos;adaptateur LoRA...
              </p>
              <p className="text-xs text-slate-500">
                Seed #{seed} · {scheduler} · lora_scale={loraScale.toFixed(2)} · {health?.gpu_name || health?.device}
              </p>
            </div>
          ) : comparison ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 flex-1">
              {/* Avant (Base LDM) */}
              <div className="bg-slate-950 border border-slate-800 rounded-xl overflow-hidden flex flex-col">
                <div className="px-3 py-2 bg-slate-900/80 border-b border-slate-800 flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-200">Avant spécialisation (LDM de base)</span>
                  <a
                    href={resolveAssetUrl(comparison.base_image_url)}
                    download={`${comparison.comparison_id}_base.png`}
                    className="text-slate-400 hover:text-white"
                    title="Télécharger l'image de base"
                  >
                    <Download className="w-3.5 h-3.5" />
                  </a>
                </div>
                <div className="p-2 flex-1 flex items-center justify-center">
                  <img
                    src={resolveAssetUrl(comparison.base_image_url)}
                    alt="Avant spécialisation - LDM de base"
                    className="w-full h-auto rounded-lg object-contain max-h-[380px]"
                  />
                </div>
                <div className="px-3 py-2 bg-slate-900/60 border-t border-slate-800 text-[11px] font-mono text-slate-400 flex justify-between">
                  <span className="inline-flex items-center gap-1">
                    <Clock className="w-3 h-3 text-slate-400" /> {comparison.base_inference_time_sec.toFixed(2)}s
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <Cpu className="w-3 h-3 text-slate-400" />{" "}
                    {comparison.base_vram_peak_mb > 0 ? `${comparison.base_vram_peak_mb.toFixed(0)} MB` : "CPU"}
                  </span>
                </div>
              </div>

              {/* Après (LDM + LoRA) */}
              <div className="bg-slate-950 border border-indigo-500/40 rounded-xl overflow-hidden flex flex-col shadow-lg shadow-indigo-500/10">
                <div className="px-3 py-2 bg-indigo-950/60 border-b border-indigo-500/30 flex items-center justify-between">
                  <span className="text-xs font-semibold text-indigo-200 flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5 text-indigo-400" />
                    Après spécialisation (LDM + LoRA)
                  </span>
                  <a
                    href={resolveAssetUrl(comparison.lora_image_url)}
                    download={`${comparison.comparison_id}_lora.png`}
                    className="text-indigo-300 hover:text-white"
                    title="Télécharger l'image LoRA"
                  >
                    <Download className="w-3.5 h-3.5" />
                  </a>
                </div>
                <div className="p-2 flex-1 flex items-center justify-center">
                  <img
                    src={resolveAssetUrl(comparison.lora_image_url)}
                    alt="Après spécialisation - LDM + LoRA"
                    className="w-full h-auto rounded-lg object-contain max-h-[380px]"
                  />
                </div>
                <div className="px-3 py-2 bg-slate-900/60 border-t border-slate-800 text-[11px] font-mono text-indigo-300 flex justify-between">
                  <span className="inline-flex items-center gap-1">
                    <Clock className="w-3 h-3" /> {comparison.lora_inference_time_sec.toFixed(2)}s
                  </span>
                  <span>scale={comparison.lora_scale.toFixed(2)}</span>
                  <span className="inline-flex items-center gap-1">
                    <Cpu className="w-3 h-3" />{" "}
                    {comparison.lora_vram_peak_mb > 0 ? `${comparison.lora_vram_peak_mb.toFixed(0)} MB` : "CPU"}
                  </span>
                </div>
              </div>
            </div>
          ) : (
            <div className="flex-1 min-h-[380px] rounded-xl bg-slate-950 border border-dashed border-slate-800 flex flex-col items-center justify-center p-8 text-center space-y-2">
              <GitCompare className="w-10 h-10 text-slate-600" />
              <p className="text-sm font-medium text-slate-300">Prêt pour la comparaison Avant / Après</p>
              <p className="text-xs text-slate-500 max-w-md">
                Choisissez un adaptateur LoRA, ajustez <code className="text-slate-300">lora_scale</code> et lancez la
                génération pour comparer le modèle pré-entraîné et sa version spécialisée à seed fixe.
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Training Convergence & Metrics Panel */}
      <section className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 space-y-4 shadow-xl">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <Activity className="w-4 h-4 text-emerald-400" />
              Convergence d&apos;Entraînement LoRA & Hyperparamètres
            </h3>
            <p className="text-xs text-slate-400">
              Suivi de la perte MSE dans l&apos;espace latent (couches ciblées : <code className="text-slate-300">to_q, to_k, to_v, to_out.0</code>).
            </p>
          </div>
          {metrics?.loss_curve_url && (
            <a
              href={resolveAssetUrl(metrics.loss_curve_url)}
              download={`${metrics.lora_name}_training_loss_curve.png`}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-200 transition self-start"
            >
              <Download className="w-3.5 h-3.5" />
              Courbe Matplotlib PNG
            </a>
          )}
        </div>

        {loadingMetrics ? (
          <div className="py-10 flex items-center justify-center gap-2 text-xs text-slate-400">
            <Loader2 className="w-4 h-4 animate-spin text-indigo-400" /> Chargement de training_loss.json...
          </div>
        ) : metrics ? (
          <div className="space-y-4">
            {/* KPI cards */}
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
              <div className="bg-slate-950 border border-slate-800 rounded-xl p-3">
                <div className="text-[11px] text-slate-400">Images Dataset</div>
                <div className="text-base font-mono font-bold text-white mt-0.5">{metrics.num_images}</div>
                <div className="text-[10px] text-slate-500">{metrics.resolution}×{metrics.resolution} px</div>
              </div>
              <div className="bg-slate-950 border border-slate-800 rounded-xl p-3">
                <div className="text-[11px] text-slate-400">Rang LoRA (r / α)</div>
                <div className="text-base font-mono font-bold text-indigo-300 mt-0.5">
                  r={metrics.rank} / α={metrics.lora_alpha}
                </div>
                <div className="text-[10px] text-slate-500">
                  {metrics.trainable_params ? `${(metrics.trainable_params / 1e6).toFixed(2)}M params` : "PEFT U-Net"}
                </div>
              </div>
              <div className="bg-slate-950 border border-slate-800 rounded-xl p-3">
                <div className="text-[11px] text-slate-400">Étapes (Steps)</div>
                <div className="text-base font-mono font-bold text-white mt-0.5">
                  {metrics.completed_steps} / {metrics.max_train_steps}
                </div>
                <div className="text-[10px] text-slate-500 font-mono">lr={metrics.learning_rate}</div>
              </div>
              <div className="bg-slate-950 border border-slate-800 rounded-xl p-3">
                <div className="text-[11px] text-slate-400">Temps d&apos;entraînement</div>
                <div className="text-base font-mono font-bold text-emerald-300 mt-0.5">
                  {metrics.training_time_sec >= 60
                    ? `${(metrics.training_time_sec / 60).toFixed(1)} min`
                    : `${metrics.training_time_sec.toFixed(1)} s`}
                </div>
                <div className="text-[10px] text-slate-500 truncate">{metrics.gpu_name || metrics.device}</div>
              </div>
              <div className="bg-slate-950 border border-slate-800 rounded-xl p-3">
                <div className="text-[11px] text-slate-400">Loss finale</div>
                <div className="text-base font-mono font-bold text-sky-300 mt-0.5">
                  {metrics.final_loss.toFixed(4)}
                </div>
                <div className="text-[10px] text-slate-500 font-mono">min: {metrics.min_loss.toFixed(4)}</div>
              </div>
              <div className="bg-slate-950 border border-slate-800 rounded-xl p-3">
                <div className="text-[11px] text-slate-400">Précision / Batch</div>
                <div className="text-base font-mono font-bold text-white mt-0.5 uppercase">
                  {metrics.mixed_precision}
                </div>
                <div className="text-[10px] text-slate-500 font-mono">
                  bs={metrics.batch_size} × accum={metrics.gradient_accumulation_steps}
                </div>
              </div>
            </div>

            {/* Interactive SVG Loss Convergence Curve */}
            <LossChartSvg history={metrics.history} />
          </div>
        ) : (
          <div className="p-6 rounded-xl bg-slate-950/70 border border-dashed border-slate-800 text-center text-xs text-slate-400 flex flex-col items-center gap-2">
            <Layers className="w-6 h-6 text-slate-600" />
            <span>
              {metricsWarning ||
                "Sélectionnez un adaptateur LoRA contenant un fichier training_loss.json pour visualiser la courbe de convergence."}
            </span>
          </div>
        )}
      </section>
    </div>
  );
}
