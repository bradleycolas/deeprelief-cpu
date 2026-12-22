# Notre contribution

DeepRelief n'entraîne aucun modèle. Les réseaux utilisés (Depth Anything
V2, MoGe-2, MiDaS, MobileSAM, TEED) sont publiés par leurs équipes
respectives. Notre travail est le système construit autour d'eux.

## Ce qui est construit et vérifié

1. **Une chaîne complète sur processeur, sans connexion.** Une seule
   analyse alimente toutes les sorties : cartes, distances, modèle 3D et
   effets concordent toujours. Chaque réseau est converti en ONNX et la
   conversion est comparée à l'original avant d'être acceptée.

2. **Une inférence tuilée.** L'image est traitée par tuiles qui se
   chevauchent ; leur échelle et leur décalage sont réconciliés pour
   gagner en détail sans raccord visible.

3. **Des distances en mètres sur une carte détaillée.** MoGe-2 donne
   l'échelle, Depth Anything V2 donne le détail. Les deux sont reliés
   par un ajustement qui résiste aux valeurs aberrantes. La distance
   focale est lue dans les données EXIF de l'image quand elle existe,
   estimée sinon.

4. **MoGe-2 avec numpy et scipy seulement.** Son post-traitement
   officiel (récupération de la focale et du décalage) est réimplémenté
   sans PyTorch. Il s'exécute dans un processus séparé pour limiter la
   mémoire utilisée.

5. **Une conversion 3D soignée.** Le ciel est écarté, les surfaces qui
   traversent un bord de profondeur sont retirées, et les fichiers PLY et
   GLB sont orientés selon la convention glTF.

6. **Un affinage par objet, optionnel.** Régions de MobileSAM, contours
   de TEED et filtre guidé par l'image. Son apport est visuel : contours
   plus nets, surfaces plus régulières. Nos mesures ne montrent pas de
   gain de précision, et nous le disons.

7. **Des rendus et effets sans dépendance lourde.** Carte à contraste
   local, carte de chaleur graduée en mètres, flou de portrait,
   brouillard, miniature et parallaxe, en numpy, scipy et PIL.

8. **Un catalogue de modèles avec leurs licences.** Chaque poids est
   épinglé à une version précise, vérifié par SHA-256 et téléchargé depuis
   sa source officielle. Une licence non commerciale est affichée et
   demande un accord explicite avant l'installation.

9. **Une évaluation reproductible.** Les chiffres publiés viennent de
   `tools/eval.py`. Protocole et résultats, y compris ceux qui ne sont pas
   en notre faveur : [evaluation.md](evaluation.md).

## Ce que nous ne revendiquons pas

- Aucun entraînement de modèle.
- Aucune formule nouvelle pour obtenir des mètres : la relation entre
  disparité et distance est la méthode standard du domaine.
- Aucune précision de ruban à mesurer : les distances sont des
  estimations.
