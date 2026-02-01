# VL-JEPA: Vision-Language Joint-Embedding Predictive Architecture

A PyTorch implementation of a **non-generative** vision-language model inspired by the JEPA (Joint-Embedding Predictive Architecture) framework. Unlike generative models (e.g., GPT, Stable Diffusion) that predict pixels or tokens, this model predicts **abstract embeddings** in a comprehensive semantic space.

## 🚀 Key Features
*   **Joint-Embedding Architecture**: Aligns Image and Text modalities without pixel reconstruction.
*   **Components**:
    *   **X-Encoder (Vision)**: Vision Transformer (ViT) to encode images.
    *   **Y-Encoder (Text)**: DistilBERT (Frozen) to provide semantic target embeddings.
    *   **Predictor**: A Transformer-based network that predicts text embeddings from vision embeddings.
*   **Self-Supervised Learning**: Uses **InfoNCE (Contrastive Loss)** to learn semantic alignment.
*   **Efficient Training**: Supports `CPU`, `MPS` (Apple Silicon), and `CUDA` (NVIDIA) acceleration.

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/VL-JEPA.git
cd VL-JEPA

# Install dependencies
pip install -r requirements.txt
```

## 🏃‍♂️ Usage

### Quick Start (CPU / Testing)
Run the training loop on a dummy dataset generated on-the-fly. This verifies the architecture and gradient flow.

```bash
python train.py --epochs 2 --batch_size 2 --dataset_size 10 --device cpu
```

### Full Training (GPU/MPS)
To stimulate a larger training run:

```bash
python train.py --epochs 50 --batch_size 16 --dataset_size 1000 --device mps
```

### Arguments
| Argument | Default | Description |
| :--- | :--- | :--- |
| `--epochs` | 2 | Number of training epochs |
| `--batch_size` | 4 | Batch size for training |
| `--dataset_size` | 20 | Number of samples in dummy dataset |
| `--device` | auto | Force device (`cpu`, `cuda`, `mps`) |
| `--pretrained` | False | Use real pretrained weights (requires internet) |

## 🧠 Architecture Overview

```mermaid
graph LR
    Image -->|ViT| Vision_Embed
    Text -->|DistilBERT| Text_Embed
    Vision_Embed -->|Predictor| Predicted_Embed
    Predicted_Embed <-->|Loss| Text_Embed
```

1.  **Image Input** $\rightarrow$ **ViT** $\rightarrow$ `Vision Embedding`
2.  **Text Input** $\rightarrow$ **DistilBERT** $\rightarrow$ `Text Embedding` (Frozen Target)
3.  **Vision Embedding** $\rightarrow$ **Predictor** $\rightarrow$ `Predicted Text Embedding`
4.  **Loss**: Minimize distance between `Predicted` and `Actual` Text embeddings (InfoNCE).

## 📂 File Structure
*   `model.py`: Defines `XEncoder`, `YEncoder`, `Predictor`, and the `VLJEPA` wrapper.
*   `train.py`: Training loop with InfoNCE loss implementation.
*   `data.py`: `DummyVLDataset` for rapid prototyping without external data download.
*   `requirements.txt`: Project dependencies.

## 📜 References
*   *Assran et al.*, "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture" (I-JEPA).
*   *LeCun*, "A Path Towards Autonomous Machine Intelligence" (JEPA Concept).
