import random
import math

class Perceptron:
    """
    Perceptron Class (Modified with Sigmoid Activation)

    This version uses the Sigmoid activation function, effectively acting as
    Logistic Regression.

    Output is a probability between 0.0 and 1.0.
    """
    def __init__(self, learning_rate=0.1, max_epochs=1000):
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.weights = []
        self.bias = 0.0

    def fit(self, X, y):
        """
        Train the perceptron on the given data.
        """
        if not X:
            return

        n_features = len(X[0])
        self.weights = [0.0] * n_features
        self.bias = 0.0

        for epoch in range(1, self.max_epochs + 1):
            total_error = 0.0

            for i in range(len(X)):
                prediction = self.predict(X[i])
                target = float(y[i])

                # Error = target - prediction
                error = target - prediction

                # Gradient Descent Update Rule for Sigmoid:
                # delta = error * prediction * (1 - prediction)
                delta = error * prediction * (1.0 - prediction)

                for j in range(n_features):
                    self.weights[j] += self.learning_rate * delta * X[i][j]

                self.bias += self.learning_rate * delta

                total_error += error * error

            if total_error < 0.001:
                print(f"Converged at epoch {epoch} (Total Error: {total_error:.4f})")
                break

    def predict(self, x):
        """
        Predict the class probability for a given input vector.
        Returns: Probability between 0.0 and 1.0.
        """
        linear_output = self._dot_product(self.weights, x) + self.bias
        return self._sigmoid(linear_output)

    def _sigmoid(self, z):
        # Clamp z to avoid overflow in exp
        if z < -500: return 0.0
        if z > 500: return 1.0
        return 1.0 / (1.0 + math.exp(-z))

    def _dot_product(self, w, x):
        return sum(w_i * x_i for w_i, x_i in zip(w, x))

if __name__ == "__main__":
    print("=== Perceptron (Sigmoid) Learning Algorithm in Python ===")

    # 1. Generate synthetic data
    random.seed(42)
    num_samples = 20
    X = []
    y = []

    print("Generating random data points...")
    for i in range(num_samples):
        x1 = random.uniform(-5, 5)
        x2 = random.uniform(-5, 5)
        X.append([x1, x2])

        if x2 > x1 + 1:
            y.append(1)
        else:
            y.append(0)

    # 2. Initialize Perceptron
    perceptron = Perceptron(learning_rate=0.5, max_epochs=5000)

    # 3. Train
    print("\nTraining Perceptron on random data...")
    perceptron.fit(X, y)

    # 4. Inspect Learned Parameters
    print(f"\nLearned Weights: [{perceptron.weights[0]:.2f}, {perceptron.weights[1]:.2f}]")
    print(f"Learned Bias: {perceptron.bias:.2f}")

    # 5. Test on new data
    print("\nTesting on new data:")
    test_points = [
        [1.0, 3.0],
        [3.0, 1.0],
        [0.0, 2.0],
        [2.0, 0.0]
    ]

    for point in test_points:
        prob = perceptron.predict(point)
        clazz = 1 if prob >= 0.5 else 0
        print(f"Point {point} -> Prob: {prob:.4f} -> Class: {clazz}")

    # ==========================================
    # DEMO: Logic Gates (AND / OR)
    # ==========================================

    print("\n=== Logic Gate Demos (Sigmoid) ===")

    logic_inputs = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0]
    ]

    # --- AND Gate ---
    and_labels = [0, 0, 0, 1]

    print("\nTraining AND Gate...")
    and_perceptron = Perceptron(learning_rate=0.5, max_epochs=5000)
    and_perceptron.fit(logic_inputs, and_labels)

    print("Testing AND Gate:")
    for inp in logic_inputs:
        prob = and_perceptron.predict(inp)
        pred = 1 if prob >= 0.5 else 0
        expected = 1 if inp[0] == 1.0 and inp[1] == 1.0 else 0
        print(f"Input: {[int(i) for i in inp]} -> Prob: {prob:.4f} -> Pred: {pred} (Exp: {expected})")

    # --- OR Gate ---
    or_labels = [0, 1, 1, 1]

    print("\nTraining OR Gate...")
    or_perceptron = Perceptron(learning_rate=0.5, max_epochs=5000)
    or_perceptron.fit(logic_inputs, or_labels)

    print("Testing OR Gate:")
    for inp in logic_inputs:
        prob = or_perceptron.predict(inp)
        pred = 1 if prob >= 0.5 else 0
        expected = 1 if inp[0] == 1.0 or inp[1] == 1.0 else 0
        print(f"Input: {[int(i) for i in inp]} -> Prob: {prob:.4f} -> Pred: {pred} (Exp: {expected})")
