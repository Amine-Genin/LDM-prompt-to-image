const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export function resolveAssetUrl(path) {
  if (!path) return "";
  if (path.startsWith("http://") || path.startsWith("https://")) {
    return path;
  }
  return `${API_BASE_URL}${path.startsWith("/") ? path : `/${path}`}`;
}

async function requestJson(endpoint, options = {}) {
  const url = `${API_BASE_URL}${endpoint}`;
  const response = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  if (!response.ok) {
    let message = `Erreur HTTP ${response.status}`;
    try {
      const errBody = await response.json();
      if (errBody?.detail) {
        message = typeof errBody.detail === "string" ? errBody.detail : JSON.stringify(errBody.detail);
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(message);
  }

  return response.json();
}

export function fetchHealth() {
  return requestJson("/api/health");
}

export function fetchSchedulers() {
  return requestJson("/api/schedulers");
}

export function generateImage(payload) {
  return requestJson("/api/generate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runLatentEvolution(payload) {
  return requestJson("/api/latent-evolution", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runExperimentCampaign(payload) {
  return requestJson("/api/experiments/run", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchExperimentResults(runId = null) {
  const query = runId ? `?run_id=${encodeURIComponent(runId)}` : "";
  return requestJson(`/api/experiments/results${query}`);
}

export function fetchLoraModels() {
  return requestJson("/api/lora/models");
}

export function compareLora(payload) {
  return requestJson("/api/lora/compare", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchLoraTrainingMetrics(loraName) {
  return requestJson(`/api/lora/training-metrics/${encodeURIComponent(loraName)}`);
}
