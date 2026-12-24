# Traducteur de mangas et manhwas

Colle l'adresse d'un chapitre (ou dépose ses images) : l'application efface le texte d'origine, redessine ce qu'il cachait, traduit en français avec Claude et relettre la planche en reprenant l'effet d'origine (couleur, dégradé, contour, lueur, taille, inclinaison) et le ton (cri, chuchotement, pensée, bruit).

Elle tourne sur un serveur GPU loué (Ubuntu, RTX 4090) et s'utilise depuis n'importe quel navigateur.

## Installation sur Vast.ai

1. Loue une RTX 4090 avec une image Ubuntu ou CUDA, **60 Go de disque**, et ajoute `-p 8000:8000` aux options Docker : sans ce port, l'interface est inaccessible.
2. Ouvre un terminal sur l'instance, puis :

```bash
git clone https://github.com/OS-AXIS/manga-translator.git
```

```bash
cd manga-translator && bash install.sh
```

```bash
python app.py
```

Une fois les modèles chargés (une à deux minutes), le terminal affiche une adresse `https://…/?token=…`. Ouvre-la telle quelle. Le navigateur prévient que le certificat n'est pas reconnu : c'est normal, le serveur fabrique le sien (« Paramètres avancés », puis « Continuer »). Si l'adresse contient `IP_DU_SERVEUR`, remplace-le par l'IP de l'instance, et 8000 par le port externe que Vast.ai a attribué au port 8000.

## Compte Claude

### Avec ton abonnement (Pro, Max…), sans crédit à acheter

Connecte Claude Code une fois sur le serveur, avant de lancer l'application ou dans un second terminal, puis laisse le champ « Clé API » vide :

```bash
claude auth login
```

Les traductions comptent dans les limites de ton abonnement. Si la limite de 5 heures tombe en plein chapitre, l'application attend et reprend seule ; la machine louée continue d'être facturée pendant ce temps. La limite de la semaine, elle, interrompt le chapitre.

C'est réservé à ton usage personnel : ne laisse personne d'autre traduire avec ton abonnement. Avant de supprimer l'instance, déconnecte-la :

```bash
claude auth logout
```

### Avec une clé API

Colle-la dans l'interface. L'usage est facturé sur platform.claude.com.

## Au quotidien

Lance `python app.py` dans `tmux` pour qu'il survive à la fermeture du terminal. Pour mettre à jour : `git pull`, puis `bash install.sh`. Attends la fin du chapitre en cours avant d'arrêter le serveur, sinon il est perdu.

À la fin de chaque chapitre, le terminal affiche la durée de chaque étape.

Si le téléchargement des modèles est ralenti par Hugging Face, crée un jeton gratuit sur leur site et relance l'installation avec `HF_TOKEN=… bash install.sh`.

## Modèles

| Étape | Modèle | Licence |
|---|---|---|
| Bulles, textes, onomatopées, cases | `mayocream/koharu-layout-highres` (RF-DETR Seg, 1920 px) | Apache-2.0 |
| OCR japonais, coréen, chinois, anglais | `PaddlePaddle/PaddleOCR-VL-1.8` | Apache-2.0 |
| Effacement sur dessin | `black-forest-labs/FLUX.2-klein-4B` | Apache-2.0 |
| Traduction | `claude-sonnet-5-6`, constante `MODEL` de `translate.py` | API Anthropic ou Claude Code |

Claude lit d'abord tout le chapitre et en tire une fiche (personnages, tutoiement, termes qui reviennent), puis traduit huit planches en même temps en la suivant. C'est ce qui rend l'application rapide : la première planche se fait attendre quelques minutes, les autres suivent vite.

Les bulles et fonds unis sont repeints de leur couleur exacte, sans modèle. `models/consigne.safetensors` contient la consigne d'effacement déjà encodée : l'encodeur de texte de FLUX (8 Go) n'a pas à être téléchargé.

## Polices

Un fichier par ton dans `fonts/` : `dialogue`, `cri`, `chuchotement`, `pensee`, `onomatopee` (et `narration` si tu en ajoutes une). Pour Anime Ace ou Wild Words, dont la licence interdit la redistribution, remplace le fichier `.ttf` en gardant son nom. Les polices livrées sont sous licence OFL (Playpen Sans, Knewave, Kalam, Bangers), complétées des signes ♥ ♪ ★ de Noto.

## Limites

- Huit planches étant traduites en même temps, une même expression peut parfois être rendue différemment d'une planche à l'autre.
- Les sites protégés par un CAPTCHA, un contrôle anti-robot, une connexion ou un paiement ne sont pas forcés : enregistre les images et dépose-les.
- N'aspire que des chapitres que tu as le droit de copier.
- Un seul style par bulle : un mot rouge isolé dans une phrase noire n'est pas repris. Le texte courbé ou en perspective est écrit droit, dans le même axe.
- De toutes petites onomatopées peuvent échapper au détecteur et rester en version originale.
- Les chapitres traduits s'accumulent dans `data/`, à vider à la main.

## Vérification

```bash
.venv/bin/python test_manga.py
```
