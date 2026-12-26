# WasteSorter AI

**Classification de déchets pour le tri automatisé : comparaison d'architectures légères sous contrainte de temps réel.**

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)
![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)
![Windows](https://img.shields.io/badge/Plateforme-Windows-0078D4)

WasteSorter AI propose une matière à partir de la photo d'un déchet : **carton, verre, métal, papier ou plastique**. Le projet compare un réseau conçu pour l'occasion, WasteCNN, à trois architectures légères. Une application web locale permet ensuite de tester les modèles.

La question de départ : quel réseau reconnaît le mieux les déchets dans un environnement varié, tout en traitant une image en moins de 100 ms dans au moins 95 % des cas ?

| Modèle retenu | Exactitude TrashNet (laboratoire) | Exactitude RealWaste (terrain) | Latence CPU p95 |
|---|---:|---:|---:|
| MobileNetV3-Large adapté avec 386 images RealWaste | **91,60 %** (327/357) | **81,66 %** (757/927) | **23,28 ms** |

## Sommaire

- [Application](#application)
- [Installation](#installation)
- [Lancement](#lancement)
- [Données](#données)
- [Modèles et entraînement](#modèles-et-entraînement)
- [Résultats](#résultats)
- [Architecture et API](#architecture-et-api)
- [Protocole et reproductibilité](#protocole-et-reproductibilité)
- [Limites et perspectives](#limites-et-perspectives)
- [Équipe et références](#équipe-et-références)

## Application

| Page | Usage |
|---|---|
| **Scan** | Importer une photo ou utiliser la webcam, puis lire le score de chaque matière |
| **Compare** | Soumettre la même photo à plusieurs modèles, jusqu'aux 13 configurations |
| **Experiments** | Consulter les données, les essais, l'adaptation, les latences et les tests |
| **About** | Lire le fonctionnement et les limites du modèle déployé |

Avec la webcam, le mode **Smart Scan** repère l'objet par rapport à un fond de référence. Il faut une caméra immobile et un fond dégagé au moment du calibrage.

Les photos sont traitées par le processus Python local. L'application ne commande aucun actionneur et ne réentraîne pas les modèles.

## Installation

### Prérequis

- Windows et PowerShell
- [uv](https://docs.astral.sh/uv/) et Git
- Un GPU NVIDIA pour la procédure complète ci-dessous, dont le contrôle exige CUDA. L'inférence seule peut s'effectuer sur CPU.

Exécuter toutes les commandes depuis la racine du projet.

### 1. Vérifier les outils

```powershell
uv --version
git --version
nvidia-smi
```

### 2. Créer l'environnement

Python et le cache restent dans le dossier du projet.

```powershell
$env:UV_PYTHON_INSTALL_DIR = Join-Path $PWD '.python'
uv venv --python 3.11 --cache-dir .uv-cache .venv
uv pip install --python .venv/Scripts/python.exe --cache-dir .uv-cache torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe --cache-dir .uv-cache -r requirements.txt
uv pip check --python .venv/Scripts/python.exe
```

### 3. Initialiser et contrôler le projet

```powershell
.venv/Scripts/python.exe -m src.init_project
.venv/Scripts/python.exe -m src.check_protocol
.venv/Scripts/python.exe -m compileall -q src
.venv/Scripts/python.exe -m src.preflight --require-cuda | Tee-Object -FilePath local/environment.json
uv pip freeze --python .venv/Scripts/python.exe | Out-File -Encoding utf8 local/requirements-lock.txt
(Get-Item experiments/run_log.jsonl).Length
```

- `init_project` conserve les contenus existants.
- `check_protocol` teste le registre d'expériences dans un dossier temporaire isolé.
- `preflight` doit réussir de vrais calculs de gradient sur CPU **et** GPU. Vérifier sa sortie avant de continuer.

> [!IMPORTANT]
> Le rapport matériel et la liste des paquets, enregistrés dans `local/`, doivent rester privés.

## Lancement

Les poids des modèles, le manifeste de sélection, la configuration P2, les classes et les rapports doivent être présents.

```powershell
.\Start-WasteSorter.ps1
```

Ce script utilise l'environnement Python du projet et lance le module `app.studio`. Équivalent manuel :

```powershell
.venv/Scripts/python.exe -m app.studio
```

Le projet contient aussi une interface Streamlit. Le lanceur Windows démarre la version Tornado décrite ici.

## Données

[TrashNet](https://github.com/garythung/trashnet) montre des objets isolés sur un fond contrôlé. [RealWaste](https://doi.org/10.3390/info14120633) montre des déchets parfois écrasés, salis ou entourés d'autres éléments. Seules leurs cinq matières communes sont retenues, soit **5 476 images**.

| ID | Matière | TrashNet | RealWaste |
|---:|---|---:|---:|
| 0 | Carton | 403 | 461 |
| 1 | Verre | 498 | 420 |
| 2 | Métal | 409 | 790 |
| 3 | Papier | 594 | 500 |
| 4 | Plastique | 480 | 921 |
| | **Total** | **2 384** | **3 092** |

Partitions figées avec la graine 42 :

| Jeu | Apprentissage ou adaptation | Validation | Test |
|---|---:|---:|---:|
| TrashNet | 1 668 | 359 | 357 |
| RealWaste | 1 547 | 618 | 927 |

Les photos associées à un même objet restent dans la même partition afin d'éviter les fuites vers le test.

**Prétraitement P2.** Les images sont ramenées à 224 × 224 pixels en conservant leurs proportions grâce à des marges, puis normalisées. Les rotations (jusqu'à 15°), retournements et recadrages s'appliquent uniquement à l'entraînement.

## Modèles et entraînement

| Architecture | Initialisation | Paramètres | MAC (millions) | Poids (Mio) |
|---|---|---:|---:|---:|
| **WasteCNN** | Aléatoire | 390 181 | 736,99 | 1,501 |
| MobileNetV3-Small | Aléatoire et ImageNet | 1 522 981 | 55,49 | 5,937 |
| MobileNetV3-Large | ImageNet | 4 208 437 | 215,32 | 16,250 |
| EfficientNet-B0 | ImageNet | 4 013 953 | 384,54 | 15,597 |

**WasteCNN** enchaîne quatre blocs `Conv 3×3 → BatchNorm → ReLU → MaxPool` de 32, 64, 128 et 256 filtres, puis une moyenne globale, un dropout de 0,3 et une couche linéaire à cinq sorties.

**Entraînement initial sur TrashNet**

- AdamW, lots de 32 images, décroissance de 0,0001 et entropie croisée
- 30 époques au maximum, avec une patience de 5 époques
- Taux d'apprentissage choisi par configuration, puis graines 42, 123 et 2027

**Adaptation à RealWaste**

- WasteCNN et MobileNetV3-Large, avec 10 %, 25 % ou 50 % du réservoir d'adaptation
- 75 mises à jour, avec 16 images de chaque domaine par lot
- Un témoin poursuivi uniquement sur TrashNet, à budget égal

L'ensemble représente **13 configurations et 39 jeux de poids**.

## Résultats

### Avant adaptation

Tests indépendants, moyennes sur trois graines. La latence couvre la chaîne du décodage à la décision, sur CPU à quatre fils, avec les poids de la graine 42.

| Modèle | Exactitude TrashNet | F1 macro TrashNet | Exactitude RealWaste | F1 macro RealWaste | p95 CPU |
|---|---:|---:|---:|---:|---:|
| WasteCNN | 71,62 % | 0,7146 | 28,98 % | 0,2261 | 38,70 ms |
| MobileNetV3-Small, aléatoire | 20,73 % | 0,0687 | 18,99 % | 0,0625 | 25,55 ms |
| MobileNetV3-Small, ImageNet | 87,96 % | 0,8805 | 54,37 % | 0,5105 | 25,64 ms |
| MobileNetV3-Large, ImageNet | 93,37 % | 0,9337 | **59,83 %** | **0,5745** | 36,64 ms |
| EfficientNet-B0, ImageNet | **94,86 %** | **0,9490** | 54,62 % | 0,5192 | 51,24 ms |

Le classement change avec le domaine : EfficientNet-B0 domine en laboratoire, MobileNetV3-Large sur le terrain.

### Effet de l'adaptation

F1 macro de **validation** de MobileNetV3-Large, moyenne sur trois graines :

| Part du réservoir RealWaste | TrashNet | RealWaste |
|---|---:|---:|
| Témoin | 0,9436 | 0,5487 |
| 10 % | 0,9396 | 0,7359 |
| **25 % (386 images)** | 0,9429 | **0,7741** |
| 50 % | 0,9407 | 0,7733 |

Avec 25 % du réservoir, le F1 gagne environ 22,5 points sur RealWaste. Doubler ce volume ne change presque rien.

### Choix du modèle

La sélection a été faite sur la validation, avant l'ouverture des tests :

1. Respecter un p95 CPU de 100 ms ou moins. Les 13 configurations y parviennent.
2. Se situer à un point au plus du meilleur F1 macro RealWaste. Seules les variantes Large à 25 % et 50 % restent.
3. Départager par la latence : 23,28 ms à 25 %, contre 25,36 ms à 50 %.

Résultats de la configuration retenue sur les tests indépendants :

| Version évaluée | Exactitude TrashNet | Exactitude RealWaste | F1 macro TrashNet | F1 macro RealWaste |
|---|---:|---:|---:|---:|
| **Poids livrés (graine 42)** | 91,60 % | 81,66 % | 0,9155 | 0,8150 |
| Moyenne sur trois graines | 92,72 % | 78,89 % | 0,9268 | 0,7835 |

Sur RealWaste, l'intervalle bootstrap à 95 % de l'exactitude des poids livrés va de 79,18 % à 83,87 %. Les confusions entre métal et plastique représentent 47 des 170 erreurs.

## Architecture et API

```mermaid
flowchart LR
    U["Navigateur<br/>HTML, CSS, JavaScript"]
    S["Serveur Tornado<br/>app/studio.py"]
    L["Smart Scan, OpenCV<br/>app/smart_scan.py"]
    M["Préparation P2 et PyTorch<br/>app/services.py"]
    R[("Rapports enregistrés")]
    P[("Poids des modèles")]

    U -->|"POST /api/scan"| S
    U -.->|"POST /api/locate (facultatif)"| S
    U -->|"GET /api/config et /api/reports"| S
    S --> M
    S -.-> L
    S --> R
    M --> P
```

| Méthode | Route | Rôle |
|---|---|---|
| `GET` | `/api/config` | Modèles, classes et seuil |
| `GET` | `/api/reports` | Tableaux expérimentaux |
| `POST` | `/api/scan` | Classification d'une image |
| `POST` | `/api/locate` | Localisation de l'objet au premier plan |

Pour `/api/scan`, le corps de la requête contient les octets de l'image (10 Mio au maximum). Les paramètres `model` et `device` désignent le modèle et le périphérique. L'en-tête `X-Scanner: local` est obligatoire et la réponse est en JSON.

| Erreur | Code HTTP |
|---|---:|
| Modèle inexistant | 400 |
| En-tête `X-Scanner` absent | 403 |
| Route `GET` inconnue | 404 |

> [!WARNING]
> L'API est prévue pour un usage local. Un hébergement partagé demanderait une authentification, des quotas et une protection des échanges.

### Repères dans le dépôt

```text
.
├── app/
│   ├── studio.py               # Serveur Tornado et routes
│   ├── services.py             # Préparation des images et prédiction
│   ├── smart_scan.py           # Localisation de l'objet
│   └── web/studio.js           # Interactions de l'interface
├── configs/                    # Données, entraînement, expériences, mesures
├── data/manifests/             # Manifestes des images (privé)
├── docs/                       # Protocole, contrats de données, phase 1
├── experiments/                # Registre des expériences (privé)
├── local/                      # Rapports propres au poste (privé)
├── src/
│   ├── waste_cnn.py            # Architecture WasteCNN
│   ├── init_project.py         # Initialisation
│   ├── preflight.py            # Contrôle du matériel
│   ├── check_protocol.py       # Vérification du protocole
│   └── experiment_log.py       # Registre des expériences
├── requirements.txt
└── Start-WasteSorter.ps1       # Lanceur Windows
```

## Protocole et reproductibilité

- [Protocole expérimental](docs/EXPERIMENTAL_PROTOCOL.md)
- [Contrats du manifeste et du registre d'expériences](docs/DATA_CONTRACTS.md)
- [Phase 1 : acquisition, audit, revue des doublons et gel du manifeste](docs/PHASE1.md)

**Mesure des latences.** Chaque configuration est mesurée en FP32 lors de trois répétitions, avec 50 passages de chauffe exclus puis 300 observations, soit 900 mesures.

**Cohérence des versions.** Conserver ensemble les poids, le manifeste de sélection, la configuration P2, les classes et les rapports. Après un changement de modèle, refaire les mesures affichées dans le tableau de bord.

<details>
<summary><strong>Figer la phase 0 : commit et tag annoté</strong></summary>

Cette étape fige le protocole **avant** toute expérience sur les données ou les modèles. Le dépôt est déjà initialisé. Si le shell courant restreint l'écriture des métadonnées Git, utiliser une session PowerShell ordinaire dans le même dossier.

Vérifier d'abord que les fichiers privés sont ignorés :

```powershell
git check-ignore data/manifests/images.csv experiments/run_log.jsonl local/environment.json local/requirements-lock.txt .venv/Scripts/python.exe
```

Les cinq chemins doivent s'afficher. Préparer ensuite le commit et relire son contenu :

```powershell
git add -- .gitignore README.md requirements.txt configs/dataset.yaml configs/training.yaml configs/experiments.yaml configs/benchmark.yaml docs/EXPERIMENTAL_PROTOCOL.md docs/DATA_CONTRACTS.md src/__init__.py src/init_project.py src/experiment_log.py src/preflight.py src/check_protocol.py
git diff --cached --check
git diff --cached --name-only
```

Créer le commit et le tag `protocol-v3-AAAAMMJJ-HHMMSS`, horodaté en UTC :

```powershell
git commit -m "Phase 0: Freeze WasteSort V3 experimental protocol"
$timestamp = (Get-Date).ToUniversalTime().ToString("yyyyMMdd-HHmmss")
$tag = "protocol-v3-$timestamp"
git tag -a $tag -m "V3 protocol frozen before dataset and model experiments"
git log -1 --format=fuller
git tag -n
git show --stat $tag
```

Pour le dossier académique, conserver une capture du contrôle matériel réussi, de la vérification du protocole et du commit avec son tag. Garder privée toute capture qui montre des informations matérielles.

</details>

## Limites et perspectives

- **Un seul objet par image.** Trier plusieurs déchets demandera de localiser chacun d'eux.
- **Un score élevé ne garantit pas la bonne réponse.** Un objet hors des cinq matières peut recevoir une prédiction assurée. Une vérification humaine reste nécessaire.
- **L'écart avec le laboratoire persiste.** L'exactitude baisse de 9,94 points entre TrashNet et RealWaste.
- **La latence est propre au poste de test.** Elle exclut la caméra, le réseau, la file d'attente et le mécanisme de tri.
- **Des essais restent à faire** : photos personnelles, caméra en conditions contrôlées, second poste, montée en charge et convoyeur réel.

La prochaine collecte devrait cibler les emballages métallisés et transparents, les objets froissés et des éclairages variés.

## Équipe et références

Projet de Vision par ordinateur et de Développement d'applications intelligentes, 5IASD, École Marocaine des Sciences de l'Ingénieur (EMSI), 2026–2027.

- **Réalisation :** Badr-Eddine Benouari, Yasser Touil, Mouhieddine Bouktib
- **Encadrement :** Wahiba Abou-Zbiba, Mounia Aarich

1. G. Thung et M. Yang, [TrashNet](https://github.com/garythung/trashnet), Stanford CS229, 2016.
2. S. Single, S. Iranmanesh et R. Raad, [RealWaste](https://doi.org/10.3390/info14120633), *Information*, 14(12), 633, 2023.
3. A. Howard et al., [Searching for MobileNetV3](https://arxiv.org/abs/1905.02244), ICCV, 2019.
4. M. Tan et Q. V. Le, [EfficientNet](https://proceedings.mlr.press/v97/tan19a.html), ICML, 2019.
