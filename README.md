# La correction d'erreur d'un juge LLM rapproche-t-elle le taux de réussite estimé du taux humain, avec un intervalle qui couvre vraiment ?

> **En bref.** La correction rend l'intervalle honnête, mais sur ce jeu elle éloigne l'estimation du taux humain au lieu de la rapprocher. Le gain n'apparaît que pour un juge très biaisé, et la conclusion repose sur un seul petit jeu. Erreur absolue moyenne au taux humain : 0,0876 [0,0781 ; 0,0977] pour Taux corrigé α/β + IC méthode delta, contre 0,0511 [0,0501 ; 0,0521] pour Taux brut du juge + IC de Wald (539 exemples de test, échelle complète).

## Sommaire

1. [La question](#la-question)
2. [Le protocole](#le-protocole)
3. [Les résultats](#les-résultats)
4. [Ce qu'il faut retenir](#ce-quil-faut-retenir)
5. [Rejouer l'expérience](#rejouer-lexpérience)
6. [Contenu du dépôt](#contenu-du-dépôt)
7. [Références](#références)
8. [Glossaire](#glossaire)

## La question

Un juge LLM note automatiquement des réponses « réussies » ou « échouées ». On publie souvent la part de réussites qu'il annonce, comme s'il ne se trompait jamais. La nouvelle approche fait étiqueter par des humains quelques dizaines de réussites et d'échecs, mesure à quelle fréquence le juge se trompe dans chaque sens, puis corrige le taux et élargit honnêtement son intervalle de confiance. Sur des données où l'on connaît le vrai taux humain, on vérifie si le taux corrigé en est plus proche que le taux brut, et si son intervalle le contient vraiment. On saura ainsi combien d'étiquettes humaines suffisent pour publier un taux défendable.

**Hypothèse testée.** Avec 30 à 60 exemples étiquetés par classe pour la calibration, le taux corrigé réduit d'au moins 30 % l'erreur absolue moyenne au taux humain par rapport au taux brut du juge quand le juge est biaisé (|brut − humain| > 3 points), et l'intervalle corrigé atteint une couverture ≥ 90 % du taux humain là où l'intervalle brut naïf couvre moins de 70 %.

| | Référence | Nouvelle approche |
|---|---|---|
| **Approche** | Taux brut du juge + intervalle de Wald naïf | Taux corrigé par α/β + intervalle par méthode delta |
| **Principe** | Le taux de réussite est la part des éléments que le juge déclare réussis, avec un intervalle binomial qui suppose le juge parfait. | On estime sur un échantillon de calibration étiqueté par des humains le taux de vrais positifs α et de faux positifs β du juge, puis on corrige p=(s−β)/(α−β). La variance combine trois sources : jeu d'évaluation, échantillon de réussites, échantillon d'échecs. |
| **Mise en œuvre** | numpy/scipy : s = moyenne des verdicts du juge sur le jeu d'évaluation ; IC 95 % de Wald s ± 1,96·sqrt(s(1−s)/N). | Réimplémentation numpy : α et β sur la calibration stratifiée (n_pos = n_neg), p̂ = (s−β)/(α−β) tronqué à [0,1], Var ≈ [s(1−s)/N + p̂²·α(1−α)/n_pos + (1−p̂)²·β(1−β)/n_neg]/(α−β)² (dérivation delta), IC 95 % normal. Aucune dépendance de modèle : les verdicts du juge sont fournis par les jeux. |
| **Modèles** | — | — |

## Le protocole

```mermaid
flowchart LR
    D["Jeu public<br/>imerad-kv/memerag"] --> S["Même découpage<br/>539 exemples de test"]
    S --> R["Référence<br/>Taux brut du juge + intervalle de Wald naïf"]
    S --> N["Nouvelle approche<br/>Taux corrigé par α/β + intervalle par méthode delta"]
    R --> M["Mêmes métriques<br/>α estimé, β estimé, Erreur absolue moyenne au taux humain, Couverture…"]
    N --> M
    M --> C["Comparaison<br/>intervalles de confiance à 95 %"]
```

- **Données** : [`imerad-kv/memerag`](https://huggingface.co/datasets/imerad-kv/memerag) (configuration `default`), évaluation sur le découpage `train` (539 exemples). Jugement de fidélité binaire d'un RAG avec étiquettes humaines et verdicts d'un juge LLM sur les mêmes éléments, en partie en français : c'est exactement la structure de données de la méthode. Complété par JailbreakBench/JBB-Behaviors (config judge_comparison, split test, 300 items, 4 juges, majorité de 3 annotateurs) pour reproduire le résultat de l'article.
- **Écarts avec des données réelles** : Contenu encyclopédique (MIRACL) et non financier ; jugement au niveau de la phrase ; effectif français de quelques centaines de lignes ; licence CC-BY-NC (évaluation interne seulement) ; JBB en anglais, domaine sécurité, 300 lignes, prévalence fixée par construction. Le biais du juge sur ces jeux n'est pas celui d'un juge interne.
- **Déroulé** : Jeu principal : MEMERAG (imerad-kv/memerag, split train), réduit au français s'il compte au moins 300 lignes, sinon gardé en entier ; étiquette humaine de fidélité et verdict du juge binarisés en 0/1. Chaque tirage prend n réussites et n échecs humains pour la calibration, par réponses entières (example_id), avec des budgets de 10 à 60 par classe ; le reste forme le lot d'évaluation, et sa vérité est le taux humain. Sur ce même lot, on compare le taux brut avec son IC de Wald au taux corrigé (α, β) avec son IC delta : erreur absolue, couverture, largeur de l'IC et décisions de seuil de 0,50 à 0,95. Les résultats principaux portent sur le budget de 40 par classe, avec des IC bootstrap, un test de Wilcoxon apparié et une comparaison à un prédicteur trivial (0,5). En complément, on lance le même protocole sur les quatre juges de JailbreakBench (judge_comparison, test), après un contrôle positif sur un juge simulé.
- **Deux échelles, un seul code** : l'échelle réduite (539 exemples, CPU, 10 s) valide la mécanique ; l'échelle complète (CPU, 4 cœurs, 9 s) donne les résultats.

![À gauche](figures/data_overview.png)

*À gauche : barres vertes dans la classe « échec » = faux positifs du juge. À droite : écart entre le taux humain et le taux brut du juge sur tout le jeu.*

**Les métriques**

| Métrique | Ce qu'elle mesure | Meilleur si |
|---|---|---|
| Erreur absolue moyenne au taux humain ★ | Écart moyen, en part de 0 à 1, entre le taux estimé et le vrai taux humain sur le lot d'évaluation. | plus bas |
| Couverture de l'IC 95 % | Part des tirages où l'intervalle de confiance contient vraiment le taux humain (idéalement proche de 95 %). | plus haut |
| Largeur moyenne de l'IC 95 % | Écart moyen entre la borne haute et la borne basse : un intervalle étroit n'a de valeur que s'il couvre. | — |
| Part de décisions de seuil erronées | Part des seuils de 0,50 à 0,95 où « borne basse au-dessus du seuil » diffère de « taux humain au-dessus du seuil ». | plus bas |
| α estimé | Part moyenne des vraies réussites que le juge déclare réussies, mesurée sur la calibration (sans objet pour la référence). | — |
| β estimé | Part moyenne des vrais échecs que le juge déclare réussis à tort, mesurée sur la calibration (sans objet pour la référence). | — |

★ métrique principale : c'est elle qui tranche la question.

## Les résultats

| Approche | α estimé | β estimé | Erreur absolue moyenne au taux humain ★ ↓ | Couverture de l'IC 95 % ↑ | Largeur moyenne de l'IC 95 % | Part de décisions de seuil erronées ↓ | Latence médiane (ms) ↓ |
|---|---|---|---|---|---|---|---|
| Taux brut du juge + IC de Wald (référence) | — | — | **0,0511 [0,0501 ; 0,0521]** | 0,165 [0,115 ; 0,215] | 0,0899 [0,0899 ; 0,09] | **0,171 [0,164 ; 0,177]** | 0,01 |
| Taux corrigé α/β + IC méthode delta (nouvelle approche) | 0,766 [0,758 ; 0,774] | 0,295 [0,287 ; 0,303] | 0,0876 [0,0781 ; 0,0977] | **0,975 [0,95 ; 0,995]** | 0,468 [0,456 ; 0,482] | 0,287 [0,28 ; 0,293] | 0,02 |

★ métrique principale · ↑ plus haut = meilleur · ↓ plus bas = meilleur · entre crochets : intervalle de confiance à 95 % (bootstrap) · en gras : la meilleure valeur.

![Valeur de chaque métrique par approche](figures/comparison.png)

*Valeur de chaque métrique par approche (★ : métrique principale, à minimiser) ; les barres d'erreur donnent l'intervalle de confiance à 95 % sur 539 exemples de test.*

![À gauche](figures/error_by_budget.png)

*À gauche : erreur moyenne (barres = écart-type entre tirages) selon le nombre d'étiquettes humaines par classe. À droite : part des tirages où l'intervalle contient le taux humain.*

![Chaque ligne est un tirage de calibration](figures/intervals_per_draw.png)

*Chaque ligne est un tirage de calibration : barre orange/bleue = intervalle de chaque approche, trait noir = taux humain sur le lot d'évaluation.*

![JailbreakBench](figures/jbb_judges.png)

*JailbreakBench : pour chacun des quatre juges, erreur moyenne au taux humain (à gauche) et couverture des intervalles (à droite), brut contre corrigé.*

**Lecture** (confiance moyenne). À l'échelle complète (539 phrases en français, 200 tirages, 40 étiquettes par classe), la correction α/β ne rapproche pas l'estimation du taux humain : l'erreur absolue moyenne passe de 0,051 (brut) à 0,088 (corrigé), et les décisions de seuil erronées de 0,171 à 0,287. Son intervalle couvre le taux humain dans 97,5 % des cas contre 16,5 % pour l'intervalle de Wald naïf, mais il est environ cinq fois plus large (0,47 contre 0,09). L'échelle réduite donne la même image (0,052 contre 0,095). Sur JailbreakBench, le gain dépend du juge : fort pour le juge très indulgent, nul ou négatif pour les juges presque exacts. Le principe de l'article (intervalle brut trop optimiste) est confirmé, mais pas l'hypothèse d'un gain d'erreur d'au moins 30 %. Cette conclusion repose sur un seul petit jeu.

## Ce qu'il faut retenir

**Réserves**

- La dégradation observée est nette sur ce jeu et ce juge, mais elle ne prouve pas que la correction dégrade toujours la mesure. La précision affichée des moyennes est exagérée.
- La couverture élevée de l'intervalle corrigé est en partie un artefact du petit jeu. Avec une calibration prélevée dans un grand lot, l'écart d'erreur et la couverture pourraient différer.

**Limites**

- MEMERAG porte sur un contenu encyclopédique jugé phrase par phrase, avec seulement quelques centaines de lignes en français : le biais de ce juge n'est pas celui d'un juge interne.
- L'intervalle delta repose sur une approximation normale, qui peut mal couvrir quand les budgets sont petits (10 par classe) ou quand α−β est faible.
- Le taux corrigé est tronqué à [0, 1] et l'on renonce à corriger si α−β < 0,05 : ces deux choix modifient légèrement les propriétés statistiques de l'estimateur.
- Les étiquettes humaines servent de vérité alors qu'elles comportent elles-mêmes du bruit, qui n'est pas modélisé.
- JailbreakBench ne compte que 300 réponses, avec une prévalence fixée par construction : les chiffres de l'article ne sont pas reproduits à l'identique.

**Pistes d'amélioration**

- Ici la correction échoue par excès de bruit, pas par erreur de méthode. Elle n'aide que si le biais du juge est grand devant l'incertitude sur α et β. C'est le cas de l'un des juges de JailbreakBench, pas de ce juge.
- Le gain de la correction dépend du biais du juge : très net pour un juge très indulgent, nul ou négatif pour un juge presque exact. Les chiffres de l'article ne sont pas retrouvés sur ces données.

## Rejouer l'expérience

```mermaid
flowchart LR
    A["1. Jeu public<br/>se faire une conviction"] --> B["2. Vos données<br/>même protocole, même code"]
    B --> C["3. Décision<br/>sur vos métriques métier"]
```

### Sur le jeu public

```bash
pip install -r requirements.txt
jupyter lab experiment.ipynb
```

Dans la cellule de paramètres : `PHASE = "public"`, puis `SCALE = "reduced"` (quelques minutes sur CPU, pour vérifier) ou `SCALE = "full"` (résultats publiés ; CPU, 4 cœurs, 9 s). Les résultats sont écrits dans `outputs/results_public.json`, les figures dans `outputs/figures/` (les résultats publiés en sont une copie, dans `results/` et `figures/`).

### Sur vos données (environnement de services financiers)

Le même protocole, sur vos données, dans votre environnement : seule la cellule `PRIVATE_CONFIG` s'adapte. Le code de cette phase a été exécuté de bout en bout sur un jeu factice écrit comme un vrai export (dossier de fichiers, CSV « ; » en Windows-1252, colonnes à faire correspondre), contre un service simulé à la convention OpenAI (clé lue dans un fichier de secret), modèles chargés hors ligne.

**1. Préparer le jeu de données.** Colonnes attendues (les noms peuvent différer : on les fait correspondre dans `PRIVATE_CONFIG["columns"]`) :

| Colonne attendue | Type | Contenu |
|---|---|---|
| `item_id` | string | Identifiant de l'élément jugé (réponse ou phrase). |
| `group_id` | string | Identifiant de la question ou conversation, pour découper sans fuite. |
| `judge_verdict` | int (0/1) | Verdict binaire du juge LLM interne sur le critère. |
| `human_label` | int (0/1) | Étiquette humaine d'expert, disponible sur un échantillon ou tout le lot. |
| `created_at` | datetime | Date de la réponse évaluée, pour le découpage temporel. |
| `criterion` | string | Critère jugé (fidélité, conformité d'une mention, etc.). |

Volume conseillé : Au moins 1 000 éléments jugés dont 400 à 600 avec étiquette humaine (au moins 100 réussites et 100 échecs), pour pouvoir évaluer la correction elle-même.

**Conditions pour que la comparaison soit concluante**

- Au moins 100 réussites et 100 échecs étiquetés par des humains, tirés au hasard et stratifiés sur le jugement humain, plus un lot de plusieurs centaines à milliers d'éléments jugés.
- Étiquetage humain indépendant du verdict du juge (annotateur sans accès au verdict), double annotation d'au moins 20 % des éléments avec accord inter-annotateurs (kappa) rapporté.
- Échantillon de calibration et lot d'évaluation tirés de la même période et de la même population (types de questions, canaux), mêmes critères et même version du juge.
- Découpage par question ou conversation (group_id) pour qu'aucun élément de la calibration ne partage sa source avec l'évaluation ; découpage temporel pour tester la stabilité de α et β.
- Un tiers des éléments étiquetés humainement servent de vérité pour vérifier que le taux corrigé est plus proche que le brut.
- Anonymisation des textes (noms, IBAN, numéros de contrat) avant étiquetage ; exclure les cas ambigus ou litigieux du calibrage, mais les compter.

**Constituer l'extraction.** Extraire les réponses évaluées par le juge sur une période donnée avec leur verdict binaire et leur critère, tirer un échantillon stratifié sur le verdict du juge et sur l'étiquette humaine pour la calibration, faire étiqueter ces éléments par des experts métier, garder le reste comme lot d'évaluation sans étiquette.

**2. Rendre les modèles disponibles hors ligne** (si l'environnement n'a pas accès à Internet) :

```bash
python download_models.py ./models --scale full   # sur un poste connecté
```

puis copier le dossier dans l'environnement et le désigner par `LOCAL_MODELS_DIR`. Les révisions téléchargées sont celles des résultats publiés.

**3. Configurer** l'environnement du notebook à partir de `private.env.example` (ou directement la cellule `PRIVATE_CONFIG`). Jamais de clé dans le notebook : une variable, un fichier de secret monté ou la saisie masquée.

| Variable | Rôle |
|---|---|
| `PRIVATE_DATA` | jeu de données : fichier ou dossier (csv, tsv, parquet, jsonl, json, xlsx) ; `fake` pour tester le code sur un jeu factice |
| `LOCAL_MODELS_DIR` | (facultatif) dossier des poids copiés localement (`org--nom/`), pour travailler sans Internet |
| `HTTPS_PROXY, SSL_CERT_FILE, PIP_INDEX_URL` | (facultatif) proxy, autorité de certification et miroir PyPI d'entreprise |
| `SERVICE_TIMEOUT_S, SERVICE_MAX_RETRIES` | (facultatif) délai (120 s) et tentatives (3) par appel de service |

**4. Lancer** avec `PHASE = "private"` (et `SCALE = "full"`). La cellule d'initialisation affiche une liste de contrôle (jeu, colonnes, modèles, services) et s'arrête sur ce qui manque, avant tout calcul. Les résultats sont écrits dans `outputs/results_private.json` (avec versions, machine, graine et empreinte des données).

**5. Interpréter.** Métriques métier à suivre : Écart entre taux brut et taux corrigé, taux humain complet comme vérité, largeur des intervalles, décisions de seuil modifiées, nombre d'étiquettes humaines nécessaire pour stabiliser α et β.

**Garde-fous.** Ne pas appliquer la correction si α−β est faible (< 0,3) ; ne pas transférer α et β d'un critère, d'une période ou d'un type de question à un autre ; signaler tout biais d'échantillonnage ; données anonymisées. En phase `private`, le notebook refuse les services publics (OpenAI, Anthropic, Mistral, Hugging Face…) et le HTTP non chiffré, n'affiche aucune donnée brute et coupe la télémétrie des bibliothèques ; avec `LOCAL_MODELS_DIR`, il travaille sans accès à Internet.

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `experiment.ipynb` | le notebook : question, données, deux approches, évaluation, analyse, bilan (sorties incluses) |
| `helpers.py` | fonctions communes : phases et échelles, services internes, lecture des données, mesures, figures |
| `results/results.json` | résultats publiés (échelle complète) : métriques, intervalles, latences, versions et machine |
| `results/results_reduced_scale.json` | résultats de l'échelle réduite (validation de la mécanique, CPU) |
| `figures/` | figures du notebook reprises dans ce README |
| `requirements.txt` | versions exactes des bibliothèques utilisées |
| `private.env.example` | variables d'environnement pour exécuter le notebook sur vos données |
| `download_models.py` | téléchargement des poids des modèles, pour un environnement sans Internet |

## Références

**Sources de l'approche**

- [From Judge Scores to Assurance Evidence: Correcting and Reporting LLM-as-a-Judge Metrics](https://arxiv.org/abs/2612.25066)
- [Criterion-Level LLM Judging Improves Human Alignment in Enterprise Evaluation](https://arxiv.org/abs/2612.24087)
- [Hidden Confidence: Certified LLM Judgment via Adaptive Representation Search](https://arxiv.org/abs/2612.24822)

**Autres jeux de données examinés**

| Jeu | Accès | Intérêt | Pourquoi pas ici |
|---|---|---|---|
| [KRLabsOrg/ragtruth-fr-translated](https://huggingface.co/datasets/KRLabsOrg/ragtruth-fr-translated) | Hugging Face, libre | 2 700 exemples de test en français avec étiquettes d'hallucination humaines. | Aucun verdict de juge fourni ; exigerait de lancer un LLM, hors budget CPU. |
| [lyon-nlp/summarization-summeval-fr-p2p](https://huggingface.co/datasets/lyon-nlp/summarization-summeval-fr-p2p) | Hugging Face, libre | Notes humaines ordinales de consistance en français. | Notes ordinales à binariser arbitrairement, pas de verdict de juge, environ 100 lignes. |
| [lytang/LLM-AggreFact](https://huggingface.co/datasets/lytang/LLM-AggreFact) | compte requis | Grand volume binaire de fidélité, étiquettes humaines. | Gated, licence cc-by-nd, anglais, pas de verdict de juge. |
| [gmartinonQM/eval-rag (due diligence, finance)](https://github.com/gmartinonQM/eval-rag) | téléchargement libre | RAG financier français avec annotations humaines et de juge, le plus proche du cas réel. | Hors Hub, format, taille et licence des données non vérifiés ; piste à ouvrir ensuite. |
| [greenbureau/rag-hallucination-dataset-fr](https://huggingface.co/datasets/greenbureau/rag-hallucination-dataset-fr) | Hugging Face, libre | 800 triplets français d'abstention. | Aucune étiquette humaine ni verdict de juge, licence absente. |

**Licences**

- Jeu de données `imerad-kv/memerag` : cc-by-nc-4.0
- Vérifier la licence de chaque modèle avant tout usage au-delà de l'évaluation.

## Glossaire

| Terme | Définition |
|---|---|
| **Juge LLM** | Modèle de langage qui donne un verdict (réussi/échoué) sur la sortie d'un autre système. |
| **Taux brut** | Part des éléments que le juge déclare réussis, sans tenir compte de ses erreurs. |
| **α (vrais positifs)** | Part des éléments réellement réussis, selon les humains, que le juge reconnaît comme réussis. |
| **β (faux positifs)** | Part des éléments réellement échoués que le juge déclare pourtant réussis. |
| **Échantillon de calibration** | Petit lot étiqueté par des humains qui sert à mesurer α et β, puis retiré de l'évaluation. |
| **Intervalle de Wald** | Intervalle binomial classique s ± 1,96·√(s(1−s)/N), qui ne prend en compte que le hasard du tirage. |
| **Méthode delta** | Approximation de la variance d'une formule à partir de ses dérivées, pour combiner plusieurs sources d'incertitude. |
| **Couverture** | Part des cas où l'intervalle de confiance contient vraiment la valeur cherchée. |
| **Bootstrap** | On retire des tirages au hasard, avec remise, pour voir à quel point un chiffre dépend de l'échantillon. |
| **Test de Wilcoxon apparié** | Test qui compare deux méthodes mesurées sur les mêmes cas, sans supposer de loi normale. |
