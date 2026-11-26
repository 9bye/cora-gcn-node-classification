# Node Classification on Cora with Graph Convolutional Networks (GCN)

A PyTorch Geometric implementation of a two-layer **Graph Convolutional Network (GCN)** for semi-supervised node classification on the **Cora** citation network dataset.

## Overview

The **Cora** dataset consists of 2,708 scientific publications classified into 7 research topics, connected by 5,429 citation links. Each node is represented by a 1,433-dimensional binary bag-of-words feature vector.

### Model Architecture
The network follows the standard Kipf & Welling (2017) formulation:
* **Layer 1:** `GCNConv(1433, 32)` $\rightarrow$ `ReLU` $\rightarrow$ `Dropout(p=0.5)`
* **Layer 2:** `GCNConv(32, 7)` $\rightarrow$ `LogSoftmax`
* **Loss & Optimizer:** `NLLLoss` with `Adam` (`lr=0.01`, `weight_decay=5e-4`) and Early Stopping (`patience=30`).

---

## Results

The model achieves **82.0% test accuracy**, reaching peak validation performance at **Epoch 52**.

| Metric | Value |
| :--- | :---: |
| **Best Validation Epoch** | 52 |
| **Test Accuracy** | **82.00%** |
| **Hidden Dimension** | 32 |

### Training Dynamics
Both training and validation loss decrease smoothly, while test accuracy stabilizes around `0.820` without severe overfitting thanks to dropout, L2 regularization, and early stopping.

![Training Curves](assets/training_curves.png)

### Latent Space Evolution (t-SNE)
To visualize how neighborhood aggregation shapes node representations, hidden embeddings were captured at four stages of training and projected into 2D using a shared t-SNE space:
1. **Epoch 0 (Untrained):** Random initialization; topics are completely mixed.
2. **Epoch 1:** Initial separation begins after a single message-passing step.
3. **Epoch 10:** Distinct topic clusters emerge.
4. **Best Model (Epoch 52):** Well-separated, compact clusters corresponding to the 7 research topics.

![Embeddings Evolution](assets/embeddings_evolution.png)

---

## Quick Start

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/cora-gcn-node-classification.git
   cd cora-gcn-node-classification

    Install dependencies:
    Bash

    pip install -r requirements.txt

    Run the notebook:
    Open notebooks/gcn_cora_classification.ipynb in Jupyter Notebook, VS Code, or Google Colab and run all cells.

References

    Kipf, T. N., & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. ICLR.


---

### Чек-лист перед `git push`:
1. В Colab сделайте **Runtime $\rightarrow$ Restart session and run all**, чтобы у всех ячеек в `.ipynb` была ровная нумерация (`[1]`, `[2]`, `[3]`...).
2. Положите оба графика в папку `assets/` под именами `training_curves.png`[cite: 3] и `embeddings_evolution.png`[cite: 2].
3. Замените `<your-username>` в `README.md` на ваш логин GitHub.