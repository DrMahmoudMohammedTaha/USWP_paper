# USWP: Pedestrian Walking Stability Prediction

This folder contains a complete, self-contained implementation of the methods and experiments described in the research paper: **"USWP: Unstable and Stable Walking Pedestrian Prediction Using GEI and Hybrid Deep–Few-Shot Learning Models"**.

---

## Method Overview

The pipeline implements walking pattern classification using **Gait Energy Images (GEIs)** across four classes:
- `Walk-Front` (Stable)
- `Walk-Side` (Stable)
- `Drunkenness` (Unstable)
- `Violent` (Unstable - e.g. Boxing, Kicking)

### 1. Preprocessing & Silhouette Extraction
To segment pedestrians in video sequences automatically:
1. **Pose Landmark Detection**: MediaPipe Pose extracts key landmarks $L = \{(x_1, y_1), \dots, (x_n, y_n)\}$.
2. **ROI / Prompt Generation**: Regions of interest (ROIs) are calculated using the bounding box of visible joints:
   $$ROI_j = \{(x, y) \mid (x_{\text{min}}^j \leq x \leq x_{\text{max}}^j) \land (y_{\text{min}}^j \leq y \leq y_{\text{max}}^j)\}$$
3. **Semantic Segmentation**: The Segment Anything Model (SAM) is prompted with the bounding box/landmarks to output a clean binary silhouette $B_t(x, y)$ for frame $t$, minimizing binary cross-entropy loss:
   $$L_{\text{seg}} = - \frac{1}{N} \sum_{i=1}^{N} \left( y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right)$$
4. **GEI Computation**: The binary silhouettes are aligned, cropped, resized, and averaged over the gait cycle frames $M$ to produce the Gait Energy Image (GEI):
   $$GEI(x, y) = \frac{1}{M} \sum_{t=1}^{M} B_t(x, y)$$

---

## Model Architectures

The implementation supports all six classification architectures investigated in the paper:

### 1. Standard Classifiers

#### MobileNet
*   An efficient, lightweight CNN utilizing **Depthwise Separable Convolutions** to reduce parameter count and computational footprint.
*   Grayscale input adapter ($1$-channel) and 4-class linear classification head.

#### Vision Transformer (ViT)
*   Processes images by splitting them into non-overlapping patches, projecting them to latent vectors, appending a learnable `[CLS]` token, adding positional embeddings, and routing them through Multi-Head Self-Attention (MHSA) encoder blocks.
*   Self-attention equation:
    $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

#### YOLOv8 Classifier
*   Features a CSP-Darknet backbone containing **C2f** blocks (CSP Bottleneck with 2 convolutions) and a **Spatial Pyramid Pooling Fast (SPPF)** block.
*   The final classification head utilizes Global Average Pooling (GAP) and a softmax output layer:
    $$F = \phi(X; \theta)$$
    $$z = \frac{1}{N} \sum_{i=1}^{N} F_i$$
    $$\hat{y} = \text{softmax}(W z + b)$$
    $$\mathcal{L} = - \sum_{c=1}^{C} y_c \log \hat{y}_c$$

### 2. Few-Shot Learning Models (4-Way 5-Shot)

Few-shot learning models evaluate the ability of the system to generalize from minimal support data:

*   **Prototypical Networks**: Maps support and query sets to a shared embedding space. Calculates class prototypes $c_k$ as the mean embedding of class $k$'s support samples, assigning queries to the nearest class using negative squared Euclidean distance:
    $$c_k = \frac{1}{|S_k|} \sum_{(x_i, y_i) \in S_k} f_\theta(x_i)$$
    $$p(y=k \mid x) = \frac{\exp(-||f_\theta(x) - c_k||^2)}{\sum_{k'} \exp(-||f_\theta(x) - c_{k'}||^2)}$$
*   **Matching Networks**: Leverages an attention mechanism with cosine similarity to map query inputs directly to a weighted combination of support set labels:
    $$a(x, x_i) = \frac{\exp(\text{cosine}(f(x), g(x_i)) / \tau)}{\sum_{j} \exp(\text{cosine}(f(x), g(x_j)) / \tau)}$$
    $$\hat{y} = \sum_{i} a(x, x_i) y_i$$
*   **Relation Networks**: Learns a dynamic similarity metric using a relation neural network module $g_\phi$ that computes similarity scores between concatenated support-query feature maps:
    $$r_{i, j} = g_\phi(conc(f_\theta(x_i), f_\theta(x_j)))$$

---

## Implementation Assumptions

For parameters not explicitly detailed in the paper, we have made the following standard research assumptions:
1.  **GEI Image Size**: Set to $88 \times 88$ pixels, which matches the standard dimensions of gait datasets like CASIA-B.
2.  **ViT Configuration**: Patch size of $8 \times 8$ (yielding 121 patches), embedding dimension of 128, 4 attention heads, 4 encoder blocks, and MLP hidden dimension of 256.
3.  **YOLOv8 PyTorch Backbone**: Formulated as a custom YOLOv8n-cls equivalent backbone using SiLU activations and standard channel scaling (16 -> 32 -> 64 -> 128).
4.  **Few-Shot Feature Extractor**: Configured as a 4-layer CNN (64-channel 3x3 Conv + BatchNorm + ReLU + 2x2 MaxPool blocks) outputting 1600-dimensional flat feature embeddings.
5.  **Optimizers**: Trained with the Adam optimizer using a learning rate of $1e-3$ ($5e-4$ for ViT) and cross-entropy loss. Few-shot networks are trained episoded-by-episode using Adam.

---

## Running the Pipeline

### 1. Install Dependencies
Install the required packages using pip:
```bash
pip install -r requirements.txt
```

### 2. Run Training and Evaluation
To generate the synthetic GEIs and train all 6 models:
```bash
python main.py --epochs 12 --episodes 150
```

This will:
1.  Initialize the walking generator and create synthetic gait silhouette sequences for `Walk-Front`, `Walk-Side`, `Drunkenness`, and `Violent` classes.
2.  Train MobileNet, ViT, and YOLOv8 classifiers.
3.  Train Prototypical, Matching, and Relation few-shot networks.
4.  Print the comparative results table.
5.  Save a markdown summary report to `experiment/results_summary.md`.
