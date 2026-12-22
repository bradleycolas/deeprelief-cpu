# DeepRelief

**Une image, des mètres, un modèle 3D. Entièrement local.**

DeepRelief convertit une image unique en carte de profondeur, en
distances estimées en mètres et en modèle tridimensionnel, sans
recours au cloud, sans processeur graphique et sans LiDAR.
L'intégralité du traitement s'effectue sur votre ordinateur, au moyen
du processeur uniquement.

## À quoi sert DeepRelief

- **Mesurer.** À partir d'une image, estimez la distance entre deux
  points : la largeur d'une pièce vue lors d'une visite, la taille d'un
  meuble, la distance d'un élément difficile d'accès. Il s'agit d'ordres
  de grandeur, non d'un relevé.
- **Voir en profondeur.** Visualisez la géométrie d'une scène :
  une carte en noir et blanc et une carte en couleurs, où chaque
  couleur correspond à une distance en mètres, accompagnée de sa
  légende.
- **Reconstruire en 3D.** Obtenez des fichiers PLY et GLB en vraies
  proportions estimées, exploitables dans les logiciels 3D courants. Le
  modèle montre ce que la caméra a vu : les faces cachées restent vides.
- **Créer des effets.** Flou de portrait, brouillard de profondeur,
  image animée par parallaxe.

## Usages possibles

Ce sont des directions auxquelles l'architecture se prête, non des
produits finis.

- **Immobilier et décoration.** Une première idée des dimensions d'une
  pièce à partir des images d'une annonce, avant la visite.
- **Robots lents.** Un robot qui avance, s'arrête, regarde et repart peut
  recevoir des distances estimées à partir d'une seule caméra. Le temps
  de traitement exclut une navigation fluide, et la sécurité exige des
  capteurs dédiés.
- **Réalité augmentée et effets visuels.** Placement d'un élément à une
  profondeur et à une échelle plausibles dans une scène réelle.
- **Retouche d'image.** Flou, brouillard et éclairage pilotés par la
  profondeur.
- **Enseignement.** Montrer ce qu'un ordinateur déduit de la profondeur à
  partir d'une seule image, et où il se trompe.
