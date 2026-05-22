# **# Classification de Postures de Yoga par Deep Learning**









##### Table des matières



###### **1. \[Présentation du projet](#présentation-du-projet)**



###### **2. \[Objectifs](#objectifs)**



###### **3. \[Dataset](#dataset)**



###### **4. \[Prétraitement des données](#prétraitement-des-données)**



###### **5. \[Modèles utilisés](#modèles-utilisés)**



###### **6. \[Métriques d'évaluation](#métriques-dévaluation)**



###### **7. \[Résultats](#résultats)**



###### **8. \[Explicabilité avec Grad-CAM](#explicabilité-avec-grad-cam)**



###### **9. \[Pipeline du projet](#pipeline-du-projet)**



###### **10. \[Technologies utilisées](#technologies-utilisées)**



###### **11. \[Installation](#installation)**



###### **12. \[Exécution](#exécution)**



###### **13. \[Fichiers générés](#fichiers-générés)**



###### **14. \[Améliorations futures](#améliorations-futures)**



###### 





#### 

#### **Présentation du projet**



Ce projet porte sur **la classification automatique de postures de yoga** à partir d'images, en s'appuyant sur des techniques de deep learning et d'apprentissage par transfert.



Trois approches sont comparées dans un cadre d'évaluation unifié :



|       Modèle     |         Type            |           Caractéristique principale           |

|------------------|-------------------------|------------------------------------------------|

| **EfficientNetV2S**  | CNN - Transfer Learning | Haute précision, architecture efficiente       |

| **MobileNetV3Large** | CNN - Transfer Learning | Légèreté, adapté aux environnements contraints |

| **YOLOv8-cl**        | Classification moderne  | Pipeline rapide via Ultralytics                |



\---



#### **Objectifs**



\- Construire un pipeline complet de classification d'images pour la reconnaissance de postures de yoga

\- Entraîner et évaluer plusieurs modèles de deep learning sur le même jeu de données

\- Comparer les performances selon des métriques standardisées

\- Visualiser les prédictions et les matrices de confusion

\- Appliquer Grad-CAM pour améliorer l'interprétabilité des modèles

\- Identifier le modèle le plus adapté à la classification de postures de yoga



\---



#### **Dataset**



Le dataset est composé d'images de postures de yoga, chaque image étant associée à une classe représentant une pose spécifique.



#### **Structure des dossiers**



```
dataset/

├── classe\\\\\\\_1/

│   ├── image\\\\\\\_1.jpg

│   ├── image\\\\\\\_2.jpg

│   └── ...

├── classe\\\\\\\_2/

│   ├── image\\\\\\\_1.jpg

│   ├── image\\\\\\\_2.jpg

│   └── ...

└── ...

```



Les données sont organisées dans un DataFrame contenant le chemin de chaque image et son label de classe, puis divisées en trois ensembles : entraînement, validation et test.



\---

#### 

#### **Prétraitement des données**



Avant l'entraînement, les étapes de prétraitement suivantes sont appliquées :



\- Redimensionnement des images à **224 × 224 pixels**

\- Conversion au format **RGB**

\- Encodage des labels de classe

\- Division en ensembles train / validation / test

\- Calcul des **poids de classes**\*\* pour gérer le déséquilibre

\- **Augmentation des données** (voir ci-dessous)



##### &#x20;**Techniques d'augmentation**



|             Technique          |          Description          |

|--------------------------------|-------------------------------|

| Rotation                       | Rotation aléatoire des images |

| Décalage horizontal / vertical | Translation de l'image        |

| Zoom                           | Mise à l'échelle aléatoire    |

| Retournement horizontal        | Symétrie gauche-droite        |

| Ajustement de luminosité       | Variation de l'exposition     |

| Transformation shear           | Cisaillement géométrique      |



\---



#### &#x20;**Modèles utilisés**



##### &#x20;   **1. EfficientNetV2S**



EfficientNetV2S est un réseau de neurones convolutif conçu pour offrir une haute précision avec une efficacité d'entraînement améliorée. Il est utilisé ici avec apprentissage par transfert.



###### &#x20;**Architecture :**



```
EfficientNetV2S (backbone préentraîné ImageNet)

\\\&#x20;   └── Global Average Pooling

\\\&#x20;   └── Batch Normalization

\\\&#x20;   └── Couche Dense

\\\&#x20;   └── Dropout

\\\&#x20;   └── Couche de classification Softmax

```



###### &#x20;**Stratégie d'entraînement :**



|              Phase           |                            Description                                                            |

|------------------------------|---------------------------------------------------------------------------------------------------|

| Phase 1 — Feature extraction | Le backbone est gelé ; seule la tête de classification est entraînée                              |

| Phase 2 — Fine-tuning        | Les dernières couches du backbone sont dégelées et entraînées avec un faible taux d'apprentissage |



\---



##### &#x20;  **2. MobileNetV3Large**



MobileNetV3Large est un réseau léger optimisé pour une classification efficace des images, particulièrement adapté au déploiement embarqué et mobile.



###### &#x20; **Architecture :**



```
MobileNetV3Large (backbone préentraîné ImageNet)

\\\&#x20;   └── Batch Normalization

\\\&#x20;   └── Dense(512, activation=ReLU)

\\\&#x20;   └── Dropout(0.4)

\\\&#x20;   └── Dense(256, activation=ReLU)

\\\&#x20;   └── Dropout(0.3)

\\\&#x20;   └── Dense(n\\\\\\\_classes, activation=Softmax)

```



###### &#x20; **Stratégie d'entraînement :**



| Phase                        |                                      Description                                    |

|------------------------------|-------------------------------------------------------------------------------------|

| Phase 1 — Feature extraction | Le backbone MobileNetV3Large est gelé                                               |

| Phase 2 — Fine-tuning        | Les dernières couches sont dégelées et affinées avec un taux d'apprentissage réduit |



\---

##### 

##### &#x20;  **3. YOLOv8-cls**



YOLOv8 est utilisé en **mode classification** via la bibliothèque Ultralytics, avec le modèle `yolov8n-cls.pt`.



###### &#x20; **Structure du dataset requise par YOLOv8** :



```
yolo\\\\\\\_dataset/

├── train/

│   ├── classe\\\\\\\_1/

│   └── classe\\\\\\\_2/

├── val/

│   ├── classe\\\\\\\_1/

│   └── classe\\\\\\\_2/

└── test/

\\\&#x20;   ├── classe\\\\\\\_1/

\\\&#x20;   └── classe\\\\\\\_2/

```



> Le dataset est automatiquement réorganisé dans cette structure avant l'entraînement.



\---

###### 

###### &#x20;**Métriques d'évaluation**



Les trois modèles sont évalués sur le **même jeu de test** pour garantir une comparaison équitable.



|       Métrique       |                             Définition                          |

|----------------------|-----------------------------------------------------------------|

| **Accuracy**             | Proportion d'images correctement classifiées                    |

| **Précision**            | Parmi les prédictions positives, quelle proportion est correcte |

| **Rappel (Recall)**      | Parmi les vrais positifs, quelle proportion est détectée        |

| **F1-Score**             | Moyenne harmonique entre la précision et le rappel              |

| **Temps d'entraînement** | Durée totale de l'entraînement                                  |





> La \*\*\*moyenne macro\*\*\* est privilégiée pour l'évaluation : elle accorde une importance égale à chaque classe, ce qui est pertinent en présence de déséquilibre.



\---



###### &#x20;**Résultats**



| Modèle           | Accuracy | Précision | Rappel | F1-Score | Temps d'entraînement |

|------------------|----------|-----------|--------|----------|----------------------|

| EfficientNetV2S  |  73.55%  |   74%     |   73%  |    72%   |       45 min         |

| MobileNetV3Large |  65.04%  |  64.69%   | 65.11% |  62.21%  |      16.39 min       |

| YOLOv8-cls       |  82.79%  |  83.20%   | 81.80% |  81.59%  |      8.25 min        |



> \*\*Résultats à compléter après l'exécution des entraînements\*\*.



Le **meilleur modèle** est sélectionné principalement sur la base du **F1-Score**, car il offre une évaluation équilibrée entre précision et rappel.



###### &#x20; **Matrice de confusion**



Une matrice de confusion est générée pour chaque modèle afin d'analyser les erreurs de classification. Elle permet d'identifier :



* Les postures correctement classifiées
* Les postures mal classifiées
* Les classes fréquemment confondues entre elles
* Les classes nécessitant davantage de données d'entraînement







#### &#x20; **Explicabilité avec Grad-CAM**



**Grad-CAM** (Gradient-weighted Class Activation Mapping) est appliqué aux modèles basés sur des CNN afin de comprendre le processus de décision du modèle.



Cette technique met en évidence **les régions de l'image** ayant influencé la prédiction, et permet ainsi de vérifier que le modèle se concentre bien sur **la posture corporelle** plutôt que sur des éléments de fond non pertinents.







###### &#x20; **Pipeline du projet**



```

\*\*1\\\\. Import des bibliothèques

2\\\\. Chargement et exploration du dataset

3\\\\. Préparation des chemins et labels

4\\\\. Division en ensembles train / val / test

5\\\\. Prétraitement et augmentation des données

\\\&#x20;      ├── 6. Entraînement EfficientNetV2S

\\\&#x20;      ├── 7. Entraînement MobileNetV3Large

\\\&#x20;      └── 8. Entraînement YOLOv8-cls

9\\\\. Évaluation sur le jeu de test

10\\\\. Génération des rapports de classification

11\\\\. Génération des matrices de confusion

12\\\\. Visualisation Grad-CAM

13\\\\. Comparaison finale des modèles\*\*

```



\---



###### &#x20; **Technologies utilisées**



| Catégorie             |                         Outils                        |

|-----------------------|-------------------------------------------------------|

| Langage               | Python                                                |

| Frameworks DL         | TensorFlow, Keras, PyTorch                            |

| Modèles               | EfficientNetV2S, MobileNetV3Large, Ultralytics YOLOv8 |

| Vision par ordinateur | OpenCV                                                |

| Analyse de données    | NumPy, Pandas                                         |

| Visualisation         | Matplotlib, Seaborn                                   |

| Évaluation            | Scikit-learn                                          |

| Environnement         | Kaggle Notebook                                       |



\---



###### &#x20; **Installation**



Installer les dépendances requises avec pip :



```

bash : pip install tensorflow ultralytics opencv-python numpy pandas matplotlib seaborn scikit-learn

```



> sur \*\*Kaggle\*\*, l'accès Internet doit être activé pour télécharger les poids préentraînés d'EfficientNetV2S, MobileNetV3Large et YOLOv8.



\---



###### &#x20; **Exécution**



1\. Ouvrir le notebook dans **Kaggle** ou **Google Colab**

2\. Activer l'**accélération GPU**

3\. Activer l'**accès Internet** si les poids préentraînés sont requis

4\. Définir correctement le **chemin vers le dataset *"***[***Yoga Posture Dataset***](https://www.kaggle.com/datasets/tr1gg3rtrash/yoga-posture-dataset)***"***

5\. Exécuter les cellules de prétraitement

6\. Entraîner EfficientNetV2S

7\. Entraîner MobileNetV3Large

8\. Entraîner YOLOv8-cls

9\. Évaluer les modèles sur le jeu de test

10\. Comparer les résultats finaux



\---



###### &#x20; **Fichiers générés**



|             Fichier           |               Description                   |

|-------------------------------|---------------------------------------------|

| `efficientnetv2s\\\\\\\_best.keras` | Meilleur modèle EfficientNetV2S sauvegardé  |

| `mobilenetv3\\\\\\\_best.keras`     | Meilleur modèle MobileNetV3Large sauvegardé |

| `yolov8\\\\\\\_best.pt`             | Meilleur modèle YOLOv8 sauvegardé           |

| `classification\\\\\\\_report.csv`  | Rapport de classification détaillé          |

| `confusion\\\\\\\_matrix.png`       | Matrices de confusion visualisées           |

| `gradcam\\\\\\\_results.png`        | Visualisations Grad-CAM                     |

| `model\\\\\\\_comparison.png`       | Graphique comparatif des modèles            |



Les résultats d'entraînement YOLOv8 sont sauvegardés dans :



runs/classify/

ou sur Kaggle : /kaggle/working/yolo\\\_runs/



\---



###### &#x20; **Améliorations futures**



\- Augmenter la taille et la diversité du dataset

\- Améliorer la qualité des images

\- Appliquer des techniques d'augmentation plus avancées

\- Tester d'autres architectures : ResNet, DenseNet, ConvNeXt

\- Effectuer une optimisation des hyperparamètres

\- Déployer le meilleur modèle dans une application web

\- Déployer le meilleur modèle dans une application mobile

\- Ajouter la \*\*reconnaissance en temps réel\*\* des postures via flux caméra

\- Approfondir l'explicabilité avec Grad-CAM++ et d'autres méthodes de visualisation





**Saif eddine ben youssef**

