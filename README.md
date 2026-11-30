# LDM Studio — Prompt → Image & Étude Expérimentale

Application académique de niveau Master basée sur l'article fondateur :
> **High-Resolution Image Synthesis with Latent Diffusion Models** — Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, Björn Ommer (*CVPR 2022*).

Ce projet associe une application **Prompt → Image** interactive à un **module d'étude expérimentale automatisée** permettant d'analyser l'impact des **schedulers**, du **Classifier-Free Guidance (CFG)**, de la **résolution spatiale** et de la **trajectoire de débruitage dans l'espace latent** ($z_t \rightarrow \mathcal{D}(z_t)$).

---

## Architecture du projet

```text
ldm-prompt-to-image/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py              # Endpoints FastAPI, CORS & fichiers statiques /outputs et /lora_weights
│   │   ├── schemas.py           # Schémas Pydantic v2 (requêtes & réponses typées)
│   │   ├── ldm_engine.py        # Pipeline LDM pré-entraîné, schedulers, extraction latente & LoRA
│   │   ├── experiments.py       # Benchmarks automatisés (schedulers, CFG, résolution, latent) + CLI
│   │   ├── lora_trainer.py      # Script d'entraînement LoRA (peft + diffusers + accelerate) + courbe loss
│   │   └── fetch_dataset_images.py # Peuplement automatique du dataset zellige_m2i (40 images 512×512)
│   ├── datasets/
│   │   ├── sample_domain/       # Exemple metadata.jsonl + verify_dataset.py
│   │   └── zellige_m2i/         # Dataset prêt à l'emploi (40 images RGB 512×512 + metadata.jsonl)
│   ├── lora_weights/            # Poids LoRA (.safetensors), training_loss.json & courbes PNG
│   ├── outputs/                 # Images générées, grilles Matplotlib, comparatifs LoRA, metrics.json/CSV
│   ├── .env.example
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── GeneratorTab.jsx     # Générateur Prompt → Image + contrôles + espace latent
│   │   │   ├── ExperimentsTab.jsx   # Visualisation des expériences, grilles & tableau des métriques
│   │   │   └── LoraTab.jsx          # Gestion LoRA, comparaison Avant/Après & courbe de loss
│   │   ├── services/
│   │   │   └── api.js               # Client HTTP centralisé
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── index.css
│   ├── nginx.conf
│   ├── package.json
│   └── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Rappel scientifique (Rombach et al., CVPR 2022)

1. **Compression perceptuelle (VAE)** : un auto-encodeur $(\mathcal{E}, \mathcal{D})$ projette une image $x \in \mathbb{R}^{3 \times H \times W}$ dans un espace latent compact $z = \mathcal{E}(x) \in \mathbb{R}^{4 \times H/8 \times W/8}$ (facteur de sous-échantillonnage $f = 8$). Une image $512 \times 512$ est ainsi débruitée sur une grille latente $64 \times 64 \times 4$.
2. **Diffusion dans l'espace latent (UNet $\epsilon_\theta$)** : le processus de débruitage itératif prédit le bruit ajouté à $z_t$ à chaque pas de temps $t$, guidé par un encodeur textuel CLIP $\tau_\theta(y)$ injecté via des couches de *Cross-Attention*.
3. **Classifier-Free Guidance (CFG)** : le paramètre `guidance_scale` ($w$) extrapole entre la prédiction non conditionnelle et la prédiction conditionnée par le prompt :
   $$\tilde{\epsilon}_\theta(z_t, t, y) = \epsilon_\theta(z_t, t, \varnothing) + w \cdot \big(\epsilon_\theta(z_t, t, y) - \epsilon_\theta(z_t, t, \varnothing)\big)$$
4. **Extraction de l'espace latent** : le moteur capture les tenseurs intermédiaires $z_t$ via `callback_on_step_end`, projette $z_t$ en RGB dans l'espace latent ($H/8 \times W/8$) et applique le décodeur VAE $\mathcal{D}(z_t)$ afin de visualiser la convergence simultanée en espace latent et en espace pixels.

---

## Endpoints API (FastAPI)

| Méthode | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | État du serveur, GPU/CPU actif, `dtype`, `model_id`, état de chargement du modèle |
| `GET` | `/api/schedulers` | Liste des schedulers supportés (`DDIM`, `Euler`, `DPM-Solver++`, `PNDM`) |
| `POST` | `/api/generate` | Génère une image Prompt → Image avec latence et pic VRAM |
| `POST` | `/api/latent-evolution` | Capture les tenseurs latents $z_t$ à plusieurs étapes + grille Matplotlib $z_t \rightarrow \mathcal{D}(z_t)$ |
| `POST` | `/api/experiments/run` | Lance la campagne complète à **seed fixe** (schedulers, CFG, résolutions, latent) |
| `GET` | `/api/experiments/results` | Charge les résultats sauvegardés dans `backend/outputs/experiments/` **sans lancer le GPU** |
| `GET` | `/api/lora/models` | Liste les adaptateurs LoRA disponibles dans `backend/lora_weights/` |
| `POST` | `/api/lora/compare` | Génère côte à côte **Avant LoRA (Base)** vs **Après LoRA** à prompt et seed identiques |
| `GET` | `/api/lora/training-metrics/{lora_name}` | Renvoie `training_loss.json` et l'URL de la courbe de convergence |

---

## Répartition en binôme (Dev vs. GPU RTX)

Ce projet est structuré pour permettre un travail efficace en binôme entre :
- **Membre A (Poste Dev — CPU / Laptop sans gros GPU)** : développement Frontend React, API FastAPI, visualisation des grilles, rédaction du rapport.
- **Membre B (Station GPU — NVIDIA RTX 4090 Ti)** : exécution des inférences lourdes en `cuda` / `float16` et génération des campagnes expérimentales.

### 1. Côté Membre A (Développement & Tests UI sans GPU)

Le moteur `LDMEngine` utilise un **chargement paresseux (*lazy loading*)** : le démarrage de FastAPI ne télécharge ni ne charge les poids Stable Diffusion tant qu'une route de génération (`POST /api/generate`, `POST /api/latent-evolution`, `POST /api/experiments/run`) n'est pas appelée.

1. Lancez le backend et le frontend localement :
   ```bash
   # Terminal 1 — Backend
   cd backend
   python -m venv .venv
   # Windows PowerShell : .venv\Scripts\Activate.ps1  |  Linux/macOS : source .venv/bin/activate
   pip install -r requirements.txt
   uvicorn app.main:app --reload --port 8000

   # Terminal 2 — Frontend
   cd frontend
   npm install
   npm run dev
   ```
2. Ouvrez `http://localhost:5173`.
3. Pour tester l'onglet **Étude Expérimentale** sans lancer de calcul sur votre CPU, il suffit de placer les dossiers générés par le Membre B dans `backend/outputs/experiments/<run_id>/` et de cliquer sur **Charger outputs/** (`GET /api/experiments/results`).
4. Si vous souhaitez malgré tout faire un test rapide sur CPU, utilisez une petite résolution (`384×384`) et peu d'étapes (`steps=10`) : le moteur bascule automatiquement sur `cpu` en `float32`.

### 2. Côté Membre B (Calculs lourds sur NVIDIA RTX 4090 Ti)

1. Copiez `backend/.env.example` vers `backend/.env` et choisissez le modèle :
   ```env
   LDM_MODEL_ID=runwayml/stable-diffusion-v1-5
   # ou : CompVis/stable-diffusion-v1-4
   LDM_DEVICE=cuda
   ```
2. Installez PyTorch avec support CUDA 12.1 puis les dépendances :
   ```bash
   cd backend
   pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r requirements.txt
   ```
3. Lancez la campagne expérimentale complète (11 images comparatives + 1 évolution latente + 4 grilles Matplotlib + `metrics.json` + `metrics.csv`) **soit depuis l'UI**, **soit directement en ligne de commande** :
   ```bash
   cd backend
   python -m app.experiments --seed 42 --steps 30 --scheduler "DPM-Solver++" --cfg 7.5 --run-name rtx4090ti_run1
   ```
4. **Partage des résultats avec le Membre A :**
   - Tous les artefacts sont autonomes dans `backend/outputs/experiments/<run_id>/` (images PNG, grilles comparatives, `metrics.json`, `metrics.csv`).
   - Envoyez ce dossier au Membre A (via archive `.zip`, clé USB, dossier partagé ou commit Git).
   - Dès qu'il est copié dans `backend/outputs/experiments/`, l'interface du Membre A le détecte immédiatement via `GET /api/experiments/results` avec toutes les images, grilles latentes et métriques VRAM/latence de la RTX 4090 Ti.

---

## Protocole LoRA en binôme (Fine-tuning & Démo Avant / Après)

Le module LoRA (*Low-Rank Adaptation*, Hu et al.) injecte des matrices de rang faible (`r=4` ou `r=8`, `lora_alpha=16`) sur les projections d'attention du U-Net (`to_q`, `to_k`, `to_v`, `to_out.0`) tout en gelant le VAE et l'encodeur CLIP. Les poids résultants ne pèsent que **quelques mégaoctets** (`.safetensors`), ce qui rend le partage en binôme immédiat.

### Étape 1 — Préparer (ou peupler automatiquement) le dataset ciblé (30 à 50 images)
1. **Option automatique (recommandée)** : générez ou récupérez 40 images `512×512` RGB + `metadata.jsonl` dans `backend/datasets/zellige_m2i/` :
   ```bash
   cd backend
   # Mode auto (téléchargement Wikimedia + repli automatique sur motifs zellige procéduraux)
   python -m app.fetch_dataset_images --mode auto --num_images 40

   # Mode 100 % hors-ligne (motifs géométriques marocains procéduraux)
   python -m app.fetch_dataset_images --mode procedural --num_images 40

   # Mode synthétique sur GPU RTX (génération via Stable Diffusion)
   python -m app.fetch_dataset_images --mode synthetic --num_images 40
   ```
2. **Option manuelle** : placez 30 à 50 images cohérentes dans `backend/datasets/mon_domaine/` avec un fichier `metadata.jsonl` (exemple dans `backend/datasets/sample_domain/metadata.jsonl`) :
   ```json
   {"file_name": "img01.png", "text": "a photo of <sks> moroccan zellige geometric mosaic tilework, vibrant cobalt blue"}
   {"file_name": "img02.png", "text": "a photo of <sks> moroccan zellige courtyard fountain arch, warm sunlight"}
   ```
   > **Conseil :** utilisez un token rare (ex. `<sks>`) dans chaque légende pour ancrer le domaine appris lors de l'inférence.
3. Validez le dataset avant l'entraînement :
   ```bash
   python datasets/sample_domain/verify_dataset.py --dataset_dir datasets/zellige_m2i
   ```

### Étape 2 — Lancer le fine-tuning LoRA sur la RTX 4090 Ti (Membre B)
Sur la machine équipée du GPU NVIDIA RTX 4090 Ti :
```bash
cd backend
python -m app.lora_trainer \
  --dataset_dir datasets/zellige_m2i \
  --output_dir lora_weights/zellige_m2i_r8 \
  --steps 500 \
  --rank 8 \
  --lora_alpha 16 \
  --lr 1e-4 \
  --batch_size 1 \
  --grad_accum 4 \
  --mixed_precision fp16
```
À la fin de l'entraînement (~2 à 4 minutes sur RTX 4090 Ti pour 500 étapes), le dossier `backend/lora_weights/zellige_m2i_r8/` contient :
- `pytorch_lora_weights.safetensors` (~3–6 Mo),
- `training_loss.json` (métadonnées + historique complet de la loss MSE et EMA),
- `training_loss_curve.png` (figure Matplotlib prête pour le rapport).

### Étape 3 — Récupérer `lora_weights/` et présenter la démo Avant / Après (Membre A)
1. Le Membre B partage le dossier léger `backend/lora_weights/zellige_m2i_r8/` (via Git, zip ou clé USB).
2. Le Membre A le copie dans son répertoire local `backend/lora_weights/`.
3. Dans l'interface React, ouvrez le **3e onglet « Fine-tuning LoRA (Avant / Après) »** :
   - Sélectionnez `zellige_m2i_r8` dans la liste (`GET /api/lora/models`) : la courbe de convergence et les métriques (nombre d'images, rang `r`, steps, temps d'entraînement, loss finale) s'affichent immédiatement sans charger le modèle SD.
   - Réglez le curseur `lora_scale` (`0.0` à `1.0`), saisissez un prompt contenant `<sks>` avec un **seed fixe**, puis lancez **Comparer Avant / Après LoRA** (`POST /api/lora/compare`) pour générer côte à côte le modèle de base et le modèle spécialisé (également sauvegardés dans `backend/outputs/lora_comparisons/`).

---

## Exécution avec Docker Compose

```bash
# Construire et démarrer le backend (port 8000) et le frontend Nginx (port 8080)
docker compose up --build
```

- Frontend : `http://localhost:8080`
- Documentation Swagger FastAPI : `http://localhost:8000/docs`

> Sur la machine RTX 4090 Ti, installez `nvidia-container-toolkit` et décommentez la section `deploy.resources.reservations.devices` dans `docker-compose.yml` avant de lancer `docker compose up --build`.
