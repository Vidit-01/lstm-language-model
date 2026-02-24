# LSTM + Self-Attention Language Model (Tiny Shakespeare)

This project implements a **word-level language model** using:

* LSTM (sequence modeling)
* Causal self-attention layer (single-head)
* Tiny Shakespeare dataset
* PyTorch

The model predicts the **next word** given a prefix and can also visualize the attention weights as a heatmap.

## Features

* Word-level tokenization
* Special tokens support (`<PAD>`, `<BOS>`, `<EOS>`, `<UNK>`)
* Custom Dataset + DataLoader
* LSTM encoder
* Scaled dot-product causal attention
* Text generation
* Attention heatmap visualization
* Training loss tracking & saving best model

## Dataset

We use **Tiny Shakespeare** from Andrej Karpathy’s char-rnn repository:

```
https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

The dataset is:

* Lowercased
* Split by whitespace
* Sentences extracted based on `.`, `!`, `?`

## Vocabulary

Vocabulary consists of:

### Special Tokens

| Token   | Description           |
| ------- | --------------------- |
| `<PAD>` | Padding token         |
| `<BOS>` | Beginning of sentence |
| `<EOS>` | End of sentence       |
| `<UNK>` | Unknown word          |

### Word Tokens

* Top **10,000 most frequent words**
* All other words mapped to `<UNK>`


## Model Architecture

```
Input Tokens
     ↓
Embedding Layer (dim=128)
     ↓
LSTM (hidden=256)
     ↓
Q, K, V linear projections
     ↓
Scaled Dot-Product Attention (causal masked)
     ↓
Linear output layer
     ↓
Softmax over vocabulary
```

### Attention Formula

$Attention(Q, K, V) = softmax\left(\frac{QK^T}{\sqrt{d}}\right)V$


Causal mask ensures tokens only attend to previous tokens.


## ⚙️ Training

### Hyperparameters

| Parameter     | Value                         |
| ------------- | ----------------------------- |
| Embedding dim | 128                           |
| Hidden dim    | 256                           |
| Batch size    | 32                            |
| Optimizer     | Adam                          |
| Learning rate | 1e-3                          |
| Epochs        | 65                            |
| Loss          | CrossEntropy (ignore `<PAD>`) |

### Training Loop

* Model trained on next-token prediction.
* Best model is saved automatically
![](static\loss.png)



## Example Input → Output

### Example 1

**Input:**

```python
sentence_generation(model, ["with"])
```

**Output:**

```
<BOS> with <UNK> <UNK> the <UNK> <UNK> bring forth on gentlemen, <UNK> <UNK> you get <UNK> be, come hither: if that right or eat, or call'd <UNK> cry course, some of your <UNK> or what you please: if a man should die in war, as they <UNK> if that this man bring out scatter'd my love! 

```

### Example 2

**Input:**

```python
sentence_generation(model, ["juliet"])
```

**Output:**

```
BOS> juliet whom the people admired after many words she wept <EOS>
```


## Attention Visualization

The project includes a function:

```
<BOS> juliet whom the people admired after many words she wept <EOS>
```
<figure>
  <img src="static\output.png" alt="Training loss curves on ">
  <figcaption>Loss Curves of Single Block Model</figcaption>
</figure>     


This helps interpret how the model focuses on previous words.
