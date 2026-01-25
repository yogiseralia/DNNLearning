import random

class Perceptron:
    """
    Perceptron Class

    The Perceptron is a simple binary classification algorithm.
    It maps an input vector x to an output value f(x) (a binary value).

    f(x) = 1 if w . x + b > 0
           0 otherwise

    where:
    - w is a vector of real-valued weights
    - . is the dot product
    - b is the bias
    """
    def __init__(self, learning_rate=0.01, max_epochs=100):
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.weights = []
        self.bias = 0.0

    def fit(self, X, y):
        """
        Train the perceptron on the given data.

        Args:
            X: List of input vectors (lists of floats).
            y: List of target labels (0 or 1).
        """
        if not X:
            return

        n_features = len(X[0])

        # Initialize weights to zeros (or small random numbers)
        self.weights = [0.0] * n_features
        self.bias = 0.0

        for epoch in range(1, self.max_epochs + 1):
            errors = 0

            # Iterate over each sample in the dataset
            for i in range(len(X)):
                prediction = self.predict(X[i])
                target = y[i]

                # Calculate error: target - prediction
                # If target matches prediction, error is 0
                error = target - prediction

                if error != 0:
                    # Update weights and bias based on the error
                    # Weight update rule: w_new = w_old + (learning_rate * error * input_value)
                    for j in range(n_features):
                        self.weights[j] += self.learning_rate * error * X[i][j]

                    # Bias update rule: b_new = b_old + (learning_rate * error)
                    self.bias += self.learning_rate * error

                    errors += 1

            # If no errors were made in this epoch, the data is perfectly classified.
            if errors == 0:
                print(f"Converged at epoch {epoch}")
                break

    def predict(self, x):
        """
        Predict the class label for a given input vector.

        Args:
            x: Input vector.

        Returns:
            Predicted class label (0 or 1).
        """
        # Calculate the linear combination of inputs and weights plus bias
        linear_output = self._dot_product(self.weights, x) + self.bias

        # Apply Step Activation Function
        # Returns 1 if input is positive (or zero), 0 otherwise
        return 1 if linear_output >= 0.0 else 0

    def _dot_product(self, w, x):
        """Helper function to calculate dot product of two vectors."""
        return sum(w_i * x_i for w_i, x_i in zip(w, x))

if __name__ == "__main__":
    print("=== Perceptron Learning Algorithm in Python ===")

    # 1. Generate synthetic data
    # We will generate random 2D points.
    # Rule: If x2 > x1 + 1, it belongs to class 1, otherwise class 0.
    random.seed(42)
    num_samples = 20
    X = []
    y = []

    print("Generating random data points...")
    for i in range(num_samples):
        x1 = random.uniform(-5, 5) # Random value between -5 and 5
        x2 = random.uniform(-5, 5)
        X.append([x1, x2])

        # Ground Truth logic: Line y = x + 1
        if x2 > x1 + 1:
            y.append(1)
        else:
            y.append(0)

        if i < 5:
            print(f"Sample {i}: [{x1:.2f}, {x2:.2f}] -> Label: {y[i]}")
    print("... (and so on)")

    # 2. Initialize Perceptron
    perceptron = Perceptron(learning_rate=0.1, max_epochs=100)

    # 3. Train
    print("\nTraining Perceptron...")
    perceptron.fit(X, y)

    # 4. Inspect Learned Parameters
    # Theoretical expectation: Weights roughly proportional to [-1, 1], bias roughly proportional to -1 (assuming w1*x1 + w2*x2 + b > 0  => -x1 + x2 -1 > 0)
    print(f"\nLearned Weights: [{perceptron.weights[0]:.2f}, {perceptron.weights[1]:.2f}]")
    print(f"Learned Bias: {perceptron.bias:.2f}")

    # 5. Test on new data
    print("\nTesting on new data:")
    test_points = [
        [1.0, 3.0], # 3 > 1 + 1 (True) -> Expect 1
        [3.0, 1.0], # 1 > 3 + 1 (False) -> Expect 0
        [0.0, 2.0], # 2 > 0 + 1 (True) -> Expect 1
        [2.0, 0.0]  # 0 > 2 + 1 (False) -> Expect 0
    ]

    for point in test_points:
        pred = perceptron.predict(point)
        print(f"Point {point} -> Prediction: {pred}")

    # ==========================================
    # DEMO: Logic Gates (AND / OR)
    # ==========================================

    print("\n=== Logic Gate Demos ===")

    # Inputs for logic gates (Truth Table inputs)
    logic_inputs = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0]
    ]

    # --- AND Gate ---
    # Output is 1 only if both inputs are 1
    and_labels = [0, 0, 0, 1]

    print("\nTraining AND Gate...")
    and_perceptron = Perceptron(learning_rate=0.1, max_epochs=20)
    and_perceptron.fit(logic_inputs, and_labels)

    print("Testing AND Gate:")
    for inp in logic_inputs:
        pred = and_perceptron.predict(inp)
        expected = 1 if inp[0] == 1.0 and inp[1] == 1.0 else 0
        print(f"Input: {[int(i) for i in inp]} -> Prediction: {pred} (Expected: {expected})")
    print(f"Learned Weights (AND): [{and_perceptron.weights[0]:.2f}, {and_perceptron.weights[1]:.2f}], Bias: {and_perceptron.bias:.2f}")

    # --- OR Gate ---
    # Output is 1 if at least one input is 1
    or_labels = [0, 1, 1, 1]

    print("\nTraining OR Gate...")
    or_perceptron = Perceptron(learning_rate=0.1, max_epochs=20)
    or_perceptron.fit(logic_inputs, or_labels)

    print("Testing OR Gate:")
    for inp in logic_inputs:
        pred = or_perceptron.predict(inp)
        expected = 1 if inp[0] == 1.0 or inp[1] == 1.0 else 0
        print(f"Input: {[int(i) for i in inp]} -> Prediction: {pred} (Expected: {expected})")
    print(f"Learned Weights (OR): [{or_perceptron.weights[0]:.2f}, {or_perceptron.weights[1]:.2f}], Bias: {or_perceptron.bias:.2f}")
