import java.util.Random
import kotlin.math.exp

/**
 * Perceptron Class (Modified with Sigmoid Activation)
 *
 * This version uses the Sigmoid activation function, effectively acting as
 * Logistic Regression (a single neuron with a smooth activation).
 *
 * Output is a probability between 0.0 and 1.0.
 */
class Perceptron(
    private val learningRate: Double = 0.1, // Increased default learning rate for sigmoid
    private val maxEpochs: Int = 1000       // Increased default epochs as convergence is slower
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
        val nFeatures = X[0].size
        weights = DoubleArray(nFeatures) // Initialize to 0.0
        bias = 0.0

        for (epoch in 1..maxEpochs) {
            var totalError = 0.0

            for (i in X.indices) {
                val prediction = predict(X[i])
                val target = y[i].toDouble()

                // Error = target - prediction
                val error = target - prediction

                // Gradient Descent Update Rule for Sigmoid (Logistic Regression):
                // w_new = w_old + learningRate * error * prediction * (1 - prediction) * input
                // Note: 'prediction * (1 - prediction)' is the derivative of Sigmoid.

                // Some implementations simplify this to just (target - prediction) * input (Cross-Entropy Loss derivative).
                // However, preserving the full derivative (MSE derivative) is instructive for "Perceptron with Sigmoid".
                // We will use the standard Delta Rule approximation here:

                val delta = error * prediction * (1 - prediction)

                for (j in 0 until nFeatures) {
                    weights[j] += learningRate * delta * X[i][j]
                }
                bias += learningRate * delta

                totalError += error * error // MSE tracking
            }

            // Convergence check (if error is very small)
            if (totalError < 0.001) {
                println("Converged at epoch $epoch (Total Error: $totalError)")
                break
            }
        }
    }

    /**
     * Predict the class probability for a given input vector.
     *
     * @param x Input vector.
     * @return Probability between 0.0 and 1.0.
     */
    fun predict(x: DoubleArray): Double {
        val linearOutput = dotProduct(weights, x) + bias
        return sigmoid(linearOutput)
    }

    private fun sigmoid(z: Double): Double {
        return 1.0 / (1.0 + exp(-z))
    }

    private fun dotProduct(w: DoubleArray, x: DoubleArray): Double {
        var sum = 0.0
        for (i in w.indices) {
            sum += w[i] * x[i]
        }
        return sum
    }

    fun getWeights(): DoubleArray = weights
    fun getBias(): Double = bias
}

fun main() {
    println("=== Perceptron (Sigmoid) Learning Algorithm in Kotlin ===")

    // 1. Generate synthetic data
    val random = Random(42)
    val numSamples = 20
    val X = Array(numSamples) { DoubleArray(2) }
    val y = IntArray(numSamples)

    println("Generating random data points...")
    for (i in 0 until numSamples) {
        val x1 = random.nextDouble() * 10 - 5
        val x2 = random.nextDouble() * 10 - 5
        X[i][0] = x1
        X[i][1] = x2

        if (x2 > x1 + 1) {
            y[i] = 1
        } else {
            y[i] = 0
        }
    }

    // 2. Initialize Perceptron
    val perceptron = Perceptron(learningRate = 0.5, maxEpochs = 5000)

    // 3. Train
    println("\nTraining Perceptron on random data...")
    perceptron.fit(X, y)

    // 4. Inspect Learned Parameters
    val w = perceptron.getWeights()
    val b = perceptron.getBias()
    println("\nLearned Weights: [${String.format("%.2f", w[0])}, ${String.format("%.2f", w[1])}]")
    println("Learned Bias: ${String.format("%.2f", b)}")

    // 5. Test
    println("\nTesting on new data:")
    val testPoints = arrayOf(
        doubleArrayOf(1.0, 3.0),
        doubleArrayOf(3.0, 1.0),
        doubleArrayOf(0.0, 2.0),
        doubleArrayOf(2.0, 0.0)
    )

    for (point in testPoints) {
        val prob = perceptron.predict(point)
        val clazz = if (prob >= 0.5) 1 else 0
        println("Point [${point[0]}, ${point[1]}] -> Prob: ${String.format("%.4f", prob)} -> Class: $clazz")
    }

    // ==========================================
    // DEMO: Logic Gates (AND / OR)
    // ==========================================

    println("\n=== Logic Gate Demos (Sigmoid) ===")

    val logicInputs = arrayOf(
        doubleArrayOf(0.0, 0.0),
        doubleArrayOf(0.0, 1.0),
        doubleArrayOf(1.0, 0.0),
        doubleArrayOf(1.0, 1.0)
    )

    // --- AND Gate ---
    val andLabels = intArrayOf(0, 0, 0, 1)

    println("\nTraining AND Gate...")
    val andPerceptron = Perceptron(learningRate = 0.5, maxEpochs = 5000)
    andPerceptron.fit(logicInputs, andLabels)

    println("Testing AND Gate:")
    for (input in logicInputs) {
        val prob = andPerceptron.predict(input)
        val pred = if (prob >= 0.5) 1 else 0
        val expected = if (input[0] == 1.0 && input[1] == 1.0) 1 else 0
        println("Input: [${input[0].toInt()}, ${input[1].toInt()}] -> Prob: ${String.format("%.4f", prob)} -> Pred: $pred (Exp: $expected)")
    }

    // --- OR Gate ---
    val orLabels = intArrayOf(0, 1, 1, 1)

    println("\nTraining OR Gate...")
    val orPerceptron = Perceptron(learningRate = 0.5, maxEpochs = 5000)
    orPerceptron.fit(logicInputs, orLabels)

    println("Testing OR Gate:")
    for (input in logicInputs) {
        val prob = orPerceptron.predict(input)
        val pred = if (prob >= 0.5) 1 else 0
        val expected = if (input[0] == 1.0 || input[1] == 1.0) 1 else 0
        println("Input: [${input[0].toInt()}, ${input[1].toInt()}] -> Prob: ${String.format("%.4f", prob)} -> Pred: $pred (Exp: $expected)")
    }
}
