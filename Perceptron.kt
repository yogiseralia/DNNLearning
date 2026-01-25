import java.util.Random

/**
 * Perceptron Class
 *
 * The Perceptron is a simple binary classification algorithm.
 * It maps an input vector x to an output value f(x) (a binary value).
 *
 * f(x) = 1 if w . x + b > 0
 *        0 otherwise
 *
 * where:
 * - w is a vector of real-valued weights
 * - . is the dot product
 * - b is the bias
 */
class Perceptron(
    private val learningRate: Double = 0.01,
    private val maxEpochs: Int = 100
) {
    private var weights: DoubleArray = doubleArrayOf()
    private var bias: Double = 0.0

    /**
     * Train the perceptron on the given data.
     *
     * @param X Array of input vectors (features).
     * @param y Array of target labels (0 or 1).
     */
    fun fit(X: Array<DoubleArray>, y: IntArray) {
        // Number of features in the input data
        val nFeatures = X[0].size

        // Initialize weights to zeros (or small random numbers)
        weights = DoubleArray(nFeatures)
        bias = 0.0

        for (epoch in 1..maxEpochs) {
            var errors = 0

            // Iterate over each sample in the dataset
            for (i in X.indices) {
                val prediction = predict(X[i])
                val target = y[i]

                // Calculate error: target - prediction
                // If target (1) and prediction (1), error = 0
                // If target (1) and prediction (0), error = 1
                // If target (0) and prediction (1), error = -1
                // If target (0) and prediction (0), error = 0
                val error = target - prediction

                if (error != 0) {
                    // Update weights and bias based on the error
                    // Weight update rule: w_new = w_old + (learning_rate * error * input_value)
                    for (j in 0 until nFeatures) {
                        weights[j] += learningRate * error * X[i][j]
                    }

                    // Bias update rule: b_new = b_old + (learning_rate * error)
                    bias += learningRate * error

                    errors++
                }
            }

            // If no errors were made in this epoch, the data is perfectly classified.
            if (errors == 0) {
                println("Converged at epoch $epoch")
                break
            }
        }
    }

    /**
     * Predict the class label for a given input vector.
     *
     * @param x Input vector.
     * @return Predicted class label (0 or 1).
     */
    fun predict(x: DoubleArray): Int {
        // Calculate the linear combination of inputs and weights plus bias
        val linearOutput = dotProduct(weights, x) + bias

        // Apply Step Activation Function
        // Returns 1 if input is positive (or zero), 0 otherwise
        return if (linearOutput >= 0.0) 1 else 0
    }

    /**
     * Helper function to calculate dot product of two vectors.
     */
    private fun dotProduct(w: DoubleArray, x: DoubleArray): Double {
        var sum = 0.0
        for (i in w.indices) {
            sum += w[i] * x[i]
        }
        return sum
    }

    // Getters for weights and bias to inspect what the model learned
    fun getWeights(): DoubleArray = weights
    fun getBias(): Double = bias
}

fun main() {
    println("=== Perceptron Learning Algorithm in Kotlin ===")

    // 1. Generate synthetic data
    // We will generate random 2D points.
    // Rule: If x2 > x1 + 1, it belongs to class 1, otherwise class 0.
    // This ensures the data is linearly separable, which Perceptron requires to converge.

    val random = Random(42) // Fixed seed for reproducibility
    val numSamples = 20
    val X = Array(numSamples) { DoubleArray(2) }
    val y = IntArray(numSamples)

    println("Generating random data points...")
    for (i in 0 until numSamples) {
        val x1 = random.nextDouble() * 10 - 5 // Random value between -5 and 5
        val x2 = random.nextDouble() * 10 - 5
        X[i][0] = x1
        X[i][1] = x2

        // Ground Truth logic: Line y = x + 1
        if (x2 > x1 + 1) {
            y[i] = 1
        } else {
            y[i] = 0
        }

        // Print first few samples
        if (i < 5) {
             println("Sample $i: [${String.format("%.2f", x1)}, ${String.format("%.2f", x2)}] -> Label: ${y[i]}")
        }
    }
    println("... (and so on)")

    // 2. Initialize Perceptron
    val perceptron = Perceptron(learningRate = 0.1, maxEpochs = 100)

    // 3. Train
    println("\nTraining Perceptron...")
    perceptron.fit(X, y)

    // 4. Inspect Learned Parameters
    val w = perceptron.getWeights()
    val b = perceptron.getBias()
    println("\nLearned Weights: [${String.format("%.2f", w[0])}, ${String.format("%.2f", w[1])}]")
    println("Learned Bias: ${String.format("%.2f", b)}")

    // Theoretical expectation:
    // Boundary is x2 - x1 - 1 = 0
    // Or -x1 + x2 - 1 = 0.
    // So weights should be roughly proportional to [-1, 1] and bias to -1.
    // Note: The algorithm might find any valid separating hyperplane.

    // 5. Test on new, unseen data
    println("\nTesting on new data:")
    val testPoints = arrayOf(
        doubleArrayOf(1.0, 3.0), // 3 > 1 + 1 (True) -> Expect 1
        doubleArrayOf(3.0, 1.0), // 1 > 3 + 1 (False) -> Expect 0
        doubleArrayOf(0.0, 2.0), // 2 > 0 + 1 (True) -> Expect 1
        doubleArrayOf(2.0, 0.0)  // 0 > 2 + 1 (False) -> Expect 0
    )

    for (point in testPoints) {
        val pred = perceptron.predict(point)
        println("Point [${point[0]}, ${point[1]}] -> Prediction: $pred")
    }

    // ==========================================
    // DEMO: Logic Gates (AND / OR)
    // ==========================================

    println("\n=== Logic Gate Demos ===")

    // Inputs for logic gates (Truth Table inputs)
    val logicInputs = arrayOf(
        doubleArrayOf(0.0, 0.0),
        doubleArrayOf(0.0, 1.0),
        doubleArrayOf(1.0, 0.0),
        doubleArrayOf(1.0, 1.0)
    )

    // --- AND Gate ---
    // Output is 1 only if both inputs are 1
    val andLabels = intArrayOf(0, 0, 0, 1)

    println("\nTraining AND Gate...")
    val andPerceptron = Perceptron(learningRate = 0.1, maxEpochs = 20)
    andPerceptron.fit(logicInputs, andLabels)

    println("Testing AND Gate:")
    for (input in logicInputs) {
        val pred = andPerceptron.predict(input)
        println("Input: [${input[0].toInt()}, ${input[1].toInt()}] -> Prediction: $pred (Expected: ${if (input[0] == 1.0 && input[1] == 1.0) 1 else 0})")
    }
    println("Learned Weights (AND): [${String.format("%.2f", andPerceptron.getWeights()[0])}, ${String.format("%.2f", andPerceptron.getWeights()[1])}], Bias: ${String.format("%.2f", andPerceptron.getBias())}")

    // --- OR Gate ---
    // Output is 1 if at least one input is 1
    val orLabels = intArrayOf(0, 1, 1, 1)

    println("\nTraining OR Gate...")
    val orPerceptron = Perceptron(learningRate = 0.1, maxEpochs = 20)
    orPerceptron.fit(logicInputs, orLabels)

    println("Testing OR Gate:")
    for (input in logicInputs) {
        val pred = orPerceptron.predict(input)
        println("Input: [${input[0].toInt()}, ${input[1].toInt()}] -> Prediction: $pred (Expected: ${if (input[0] == 1.0 || input[1] == 1.0) 1 else 0})")
    }
    println("Learned Weights (OR): [${String.format("%.2f", orPerceptron.getWeights()[0])}, ${String.format("%.2f", orPerceptron.getWeights()[1])}], Bias: ${String.format("%.2f", orPerceptron.getBias())}")
}
