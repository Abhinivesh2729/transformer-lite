# Mini Transformer

## Overview

This project demonstrates a **minimal Transformer-based model** built from scratch using PyTorch.

The model learns simple numerical patterns such as:

```
[1, 2, 3] → [2, 3, 4]
[10, 20, 30] → [20, 30, 40]
```

This serves as a **toy example of how Large Language Models (LLMs) work**, where the model predicts the next token in a sequence.

---

## Architecture

This is a **lightweight decoder-style Transformer**, not a full encoder-decoder model.

### Components:

1. **Embedding Layer**

   * Converts input tokens (numbers) into dense vectors

2. **Multi-Head Self-Attention**

   * Allows each token to attend to other tokens in the sequence

3. **Residual Connection + Layer Normalization**

   * Stabilizes training and improves convergence

4. **Linear Output Layer**

   * Predicts the next token for each position

---

### Architecture Flow

```
Input → Embedding → Self-Attention → LayerNorm → Linear → Output
```

---

## Key Concept

This model follows the same principle as GPT-style models:

> Predict the next token based on previous tokens.

---

## How to Run

### 1. Setup Environment

```bash
python -m venv venv
source venv/bin/activate
pip install torch numpy==1.26.4
```

---

### 2. Train the Model

```bash
python transformer_training.py
```

This will train the model and save:

```
transformer_model.pth
```

---

### 3. Run Interactive Mode

```bash
python interact.py
```

Example:

```
Input: 1 2 3
Output: [2, 3, 4]
```

---

## Project Structure

```
.
├── transformer_training.py   # Training script
├── interact.py              # CLI interaction script
├── data.json                # Training dataset
├── transformer_model.pth    # Saved model (after training)
```

---

## Notes

* This is a **minimal educational implementation**
* Not intended for production use
* Demonstrates the **core idea behind transformers and LLMs**

---

## License

MIT License
