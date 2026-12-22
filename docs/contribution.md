# Notre contribution

DeepRelief n'entraîne aucun modèle. Les réseaux utilisés (Depth Anything
V2, MoGe-2, MiDaS, MobileSAM, TEED) sont des briques publiées par leurs
équipes respectives. Notre travail est le système construit autour
d'elles, et chaque couche revendiquée ci-dessous est appuyée par une
mesure ou un test reproductible dans ce dépôt.

## Ce qui est construit et vérifié

1. **Une architecture 100 % locale sur CPU.** Inférence ONNX tuilée
   avec réconciliation d'échelle entre tuiles, qui fait tourner sur un
   portable ordinaire des modèles pensés pour GPU. Pics mesurés sur
   une petite machine virtuelle 2 cœurs : 0,6 Go de RAM et ~9 s par
   photo en mode standard ; 1,4 Go et ~46 s en mode qualité.

2. **Une fusion d'ensemble mesurée.** Depth Anything V2 et MiDaS,
   alignés par moindres carrés et fusionnés par médiane pixel à
   pixel : +1,5 point de δ1 sur notre protocole (0,802 contre 0,817,
   40 images).

3. **Une chaîne qualité originale.** Consolidation des régions par
   plans ajustés sur les masques de MobileSAM, barrière de contours
   TEED, filtre guidé par l'image. Les réglages ont été choisis par
   comparaisons A/B ; un réglage plus fort a été rejeté parce qu'il
   laissait fuir la texture de la photo dans la profondeur.

4. **MoGe-2 rendu utilisable sur CPU.** Sa sortie brute est
   inexploitable sans le post-traitement officiel. Nous l'avons
   réimplémenté proprement avec numpy et scipy seulement
   (récupération de la focale et du décalage par optimisation), ce
   qui fournit des distances en mètres et un angle de vue estimé.
   Vérifié sur photos réelles : dans une salle de cours, l'étudiant
   au centre est estimé à 1,95 m et l'écran à 11,24 m.

5. **Une conversion 3D soignée.** Ciel traité comme l'infini,
   sur-échantillonnage bilatéral joint guidé par la photo, exports
   PLY et GLB. Un bug réel de désynchronisation des couleurs dans
   l'export GLB a été trouvé et corrigé pendant le développement.

6. **Des rendus et effets en pur numpy/PIL** (aucune dépendance
   lourde) : carte de profondeur noir et blanc à contraste renforcé,
   variante relief ombré, carte couleur spectrale, flou portrait,
   brouillard de profondeur, GIF de parallaxe.

7. **Des adaptateurs de modèles prouvés.** Brancher une autre
   famille de modèles se fait par un petit adaptateur (une fonction
   qui reçoit la photo et rend la profondeur), démontré avec MiDaS
   puis avec MoGe-2. À l'intérieur de la famille Depth Anything V2,
   changer de taille (Small, Base, Large) ne demande aucun code.

8. **Une mesure honnête, y compris contre nous.** Notre premier
   protocole de notation sous-évaluait systématiquement les modèles
   qui parlent en format inverse : nous avons publié 0,845 de δ1
   alors que le biais venait de notre conversion, pas du modèle.
   Après correction avec la méthode standard du domaine (chaque
   modèle converti selon son format, comme dans les publications
   officielles, protocole identique pour tous, 30 images NYU) :
   Small 0,959, Base 0,963, Large 0,963, MoGe-2 0,932. L'écart est
   documenté au lieu d'être caché.

## Ce qui est conçu et décidé, pas encore intégré

- Le catalogue complet de modèles au choix de l'utilisateur, avec la
  licence de chaque modèle affichée avant son téléchargement (aucun
  poids n'est redistribué ; chacun télécharge depuis la source
  officielle). Licences en jeu : Depth Anything V2 Small Apache-2.0,
  Base et Large CC-BY-NC, MoGe-2 MIT.
- Les trois modes de sortie : carte seule ; carte + couleur ;
  pack complet avec distances (carte graduée en mètres, règle
  cliquable dans la vue 3D, proportions 3D vraies). Les fichiers 3D
  (PLY/GLB) sont réservés au mode distances, seul mode dont les
  proportions sont justes.
- MoGe en mode léger comme donneur d'échelle pour la carte
  détaillée : validé par mesure (à 1200 tokens, ~3 s, échelle et
  angle de vue stables), l'intégration reste à faire.

## Ce que nous ne revendiquons pas

- Aucun entraînement de modèle.
- Aucune formule nouvelle pour obtenir des mètres : la conversion
  utilisée est la méthode standard du domaine.
- Aucune précision de ruban à mesurer : les distances des modèles
  sont des estimations, typiquement à ±10-25 %.
