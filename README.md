<div align="center">

# MM-CTR Prediction Architecture

Solution hybride pour le **WWW 2025 Multimodal CTR Prediction Challenge (Task 2)**

![Score](https://img.shields.io/badge/Score%20final-0.7912-F2A100?style=for-the-badge&labelColor=12142B)
![Task](https://img.shields.io/badge/Task-2%20Multimodal%20CTR-7C5CFF?style=for-the-badge&labelColor=12142B)
![Framework](https://img.shields.io/badge/PyTorch-DCNv2%20%2B%20QIN-19C3FF?style=for-the-badge&labelColor=12142B)

</div>

## À propos de la compétition

Le WWW 2025 MM-CTR Challenge porte sur la prédiction du taux de clic (CTR) dans un système de recommandation multimodal. À partir de l'historique d'un utilisateur et d'un item candidat, le modèle prédit la probabilité de clic. La Task 2 impose d'utiliser les **embeddings multimodaux (image + texte) fournis par les organisateurs**, sans ré-extraire de features depuis les images ou vidéos. Les données viennent du dataset MicroLens-1M, le classement se fait sur l'AUC et les soumissions passent par Codabench.

## Architecture

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontFamily":"Inter, Segoe UI, Arial, sans-serif","fontSize":"15px","lineColor":"#8A90C8"}}}%%
flowchart TD
    IN["<b>Input Data</b><br/>User ID · Candidate Item ID · User History<br/>Item Tags · Multimodal Embedding · Likes / Views"]:::cyan

    subgraph S1["① Item Encoder"]
        direction TB
        A1["Multimodal<br/>Embedding"]:::violet
        A2["Tag<br/>Embedding"]:::violet
        A3["ID<br/>Embedding"]:::violet
        AF["<b>Gated Multimodal Fusion</b><br/>Combines ID + Tags + Multimodal information"]:::violetStrong
        A1 --> AF
        A2 --> AF
        A3 --> AF
    end

    subgraph S2["② Sequence Learning"]
        direction TB
        B1["User History + [CLS Candidate]"]:::coral
        B2["<b>Transformer Encoder</b><br/>Self-Attention · Position / Recency · Padding Mask"]:::coralStrong
        B3["Short-term"]:::coral
        B4["Mean / Max"]:::coral
        B5["CLS interest"]:::coral
        B6["Parallel Target Attention<br/>+ Similarity Features"]:::coral
        B1 --> B2
        B2 --> B3 & B4 & B5
        B3 & B4 & B5 --> B6
    end

    COMB["<b>Combined Representation</b><br/>User Features + Item Features + Interaction Features"]:::cyan

    subgraph S3["Three Parallel Branches"]
        direction LR
        C1["<b>DCNv2</b><br/>Feature Crosses"]:::amber
        C2["<b>DNN</b><br/>Nonlinear Patterns"]:::amber
        C3["<b>QIN</b><br/>Quadratic Interactions"]:::amber
    end

    CAT["<b>Concatenation</b><br/>Fusion des résultats des trois branches"]:::green
    MLP["<b>MLP Prediction Head</b><br/>Final Click Probability"]:::violet
    OUT(["🏆 <b>Score final · 0.7912</b>"]):::gold

    IN --> S1 --> S2 --> COMB
    COMB --> C1 & C2 & C3
    C1 & C2 & C3 --> CAT --> MLP --> OUT

    classDef cyan fill:#CFF1FF,stroke:#0891C7,stroke-width:2px,color:#0B1030
    classDef violet fill:#E4DDFF,stroke:#6A48F0,stroke-width:2px,color:#0B1030
    classDef violetStrong fill:#C9BBFF,stroke:#6A48F0,stroke-width:2px,color:#0B1030
    classDef coral fill:#FFE0D6,stroke:#E5532E,stroke-width:2px,color:#0B1030
    classDef coralStrong fill:#FFC4B0,stroke:#E5532E,stroke-width:2px,color:#0B1030
    classDef amber fill:#FFEBB8,stroke:#D98E00,stroke-width:2px,color:#0B1030
    classDef green fill:#C6F5E3,stroke:#0BA676,stroke-width:2px,color:#0B1030
    classDef gold fill:#FFC23D,stroke:#B97800,stroke-width:4px,color:#0B1030
    style S1 fill:#F3F0FF,stroke:#6A48F0,stroke-width:2px,stroke-dasharray:6 4,color:#0B1030
    style S2 fill:#FFF3EE,stroke:#E5532E,stroke-width:2px,stroke-dasharray:6 4,color:#0B1030
    style S3 fill:#FFF8E6,stroke:#D98E00,stroke-width:2px,stroke-dasharray:6 4,color:#0B1030
```

## Résumé des étapes

| | Étape | Rôle |
|---|---|---|
| 🟣 | **Item Encoder** | Fusionne embedding multimodal, tags et ID de chaque item avec un mécanisme de gating. |
| 🟠 | **Sequence Learning** | Un Transformer lit l'historique avec le candidat en token CLS (récence, masque de padding) et produit trois résumés : court terme, moyenne/max et intérêt CLS. Une attention sur la cible et des features de similarité tournent en parallèle. |
| 🟡 | **Branches parallèles** | DCNv2 pour les croisements explicites, DNN pour les motifs non linéaires, QIN pour les interactions quadratiques. |
| 🟢 | **Concaténation + tête MLP** | Réunit les trois branches et produit la probabilité de clic finale. |
