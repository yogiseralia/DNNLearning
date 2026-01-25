# Perceptron Learning Algorithm

This repository contains implementations of the Perceptron Learning Algorithm in **Kotlin** and **Python**.

## What is a Perceptron?

The Perceptron is one of the simplest artificial neural networks, used for binary classification. It models a single neuron.

Given an input vector $x = [x_1, x_2, ..., x_n]$, the perceptron calculates a weighted sum:

$$ z = w_1 x_1 + w_2 x_2 + ... + w_n x_n + b $$

where $w$ represents the **weights** and $b$ is the **bias**.

It then applies a **step function** (activation function) to determine the output:
- Output is `1` if $z \ge 0$
- Output is `0` if $z < 0$

### How it Learns

The algorithm iteratively adjusts the weights and bias to minimize classification errors.

For each training sample $(x, target)$:
1. Calculate prediction: $y_{pred} = step(w \cdot x + b)$
2. Calculate error: $error = target - y_{pred}$
3. Update weights: $w \leftarrow w + \eta \cdot error \cdot x$
4. Update bias: $b \leftarrow b + \eta \cdot error$

where $\eta$ (eta) is the **learning rate**.

---

## Implementations

### 1. Kotlin (`Perceptron.kt`)

A standalone Kotlin file implementing the algorithm without any external dependencies.

#### How to Run in IntelliJ IDEA
1. Open IntelliJ IDEA.
2. Create a new Kotlin project (or open this folder if it's already a project).
3. If you just have the file:
   - Create a new Kotlin file named `Perceptron.kt`.
   - Copy the content of `Perceptron.kt` from this repo into that file.
4. Locate the `fun main()` function in the file.
5. Click the green "Run" arrow next to `main()` in the gutter.

### 2. Python (`perceptron.py`)

A standalone Python script mirroring the Kotlin implementation.

#### How to Run
Ensure you have Python installed. Run the script from the terminal:

```bash
python3 perceptron.py
```

## Data

Both implementations generate synthetic 2D data that is **linearly separable**.
- The decision boundary used for generation is $x_2 > x_1 + 1$.
- Points satisfying this are Class 1, otherwise Class 0.
- The algorithm trains on this data and prints the learned weights and bias.
