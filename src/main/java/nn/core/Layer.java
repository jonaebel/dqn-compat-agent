package nn.core;

import nn.math.Matrix;
import nn.math.MatrixMultiplication;
import nn.math.activationFunctions.ActivationFunction;
import nn.math.activationFunctions.LeakyReLu;
import nn.math.activationFunctions.ReLu;
import nn.math.weightInitialization.HeNormal;
import nn.math.weightInitialization.WeightInitialization;
import nn.math.weightInitialization.XavierNormal;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;

public class Layer {


    private double[] biases; // 1D
    private Matrix weights; // Neuron * Weights -> 2D

    private Matrix last_input; // 2D
    private Matrix last_z; // 2D
    private final ActivationFunction activation_function;
    private record gradient_result(Matrix grad_weights, double[] grad_biases, Matrix grad_input) {}




    public Layer(int count, int inputs_per_neuron, ActivationFunction activation_function, WeightInitialization weight_init) { //  Ein Layer braucht neuronenzahl, inputs pro neuron -> Matrix

        this.activation_function = activation_function;
        this.weights = weight_init.compute(inputs_per_neuron, count).transpose(); //
        this.biases = new double[count];
        this.last_input = new Matrix(1, inputs_per_neuron);
        this.last_z = new Matrix(1,count);


    }

    public Layer(int count, int inputs_per_neuron, ActivationFunction activation_function) {
        this(count, inputs_per_neuron, activation_function, defaultInit(activation_function));
    }

    private static WeightInitialization defaultInit(ActivationFunction activation) {
        if (activation instanceof LeakyReLu || activation instanceof ReLu)
            return new HeNormal();
        return new XavierNormal();
    }

    public Matrix feed_forward(Matrix batch) { // Batching

        last_input = batch;
        last_z = MatrixMultiplication.multiplyBT(batch, weights).addVector(biases);
        return activation_function.apply(last_z);

    }
    public void save(DataOutputStream dos) throws IOException {
        double[][] w = weights.getValues();
        dos.writeInt(w.length);
        dos.writeInt(w[0].length);

        for (double[] row : w) {
            for(double v : row) {
                dos.writeDouble(v);
            }
        }
        dos.writeInt(biases.length);
        for(double b : biases) {
            dos.writeDouble(b);
        }
    }
    public void load(DataInputStream dis) throws IOException {
        int rows = dis.readInt(), cols = dis.readInt();
        double[][] w = new double[rows][cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                w[i][j] = dis.readDouble();
        this.weights = new Matrix(w);
        int len = dis.readInt();
        this.biases = new double[len];
        for (int i = 0; i < len; i++)
            this.biases[i] = dis.readDouble();
    }
    /*public gradient_result compute_gradients(Matrix grad_ouput) {
        return grad_ouput;
    }*/

    private static final double CLIP_NORM = 1.0;

    public Matrix backpropagation(Matrix grad_output, double lr) {
        return backpropagation(grad_output, lr, 0.0);
    }

    public Matrix backpropagation(Matrix grad_output, double lr, double weightDecay) {

        int batch_size = last_input.getRows();
        Matrix delta = grad_output.hadamard(activation_function.derivative(last_z)); // Delta = grad * activation'(z)
        Matrix grad_weights = MatrixMultiplication.multiplyATB(delta, last_input); //     // 2. grad_weights = delta^T @ last_input / batch    [count × inputs]

        double[] grad_biases = new double[biases.length];
        double[][] dv = delta.getValues();
        for(int i = 0; i < batch_size; i++) {
            for(int j = 0; j < biases.length; j++) {
                grad_biases[j]  += dv[i][j];

            }
        }
        // zurückgeben
        Matrix grad_input = delta.matmul(weights);

        // Gradient Clipping: L2-Norm über grad_weights + grad_biases zusammen begrenzen,
        // damit einzelne Ausreißer (z.B. große TD-Fehler) keine explodierenden Updates erzeugen.
        double sum_squares = 0.0;
        for(double[] row : grad_weights.getValues())
            for(double v : row) sum_squares += v * v;
        for(double v : grad_biases) sum_squares += v * v;

        double norm = Math.sqrt(sum_squares);
        if(norm > CLIP_NORM) {
            double scale = CLIP_NORM / norm;
            grad_weights = grad_weights.multiply(scale);
            for(int i = 0; i < grad_biases.length; i++) grad_biases[i] *= scale;
        }

        // Weights und biases updaten

        weights = weights.subtract(grad_weights.multiply(lr));
        // Decoupled Weight Decay (AdamW-Stil): wirkt nur auf die Weights, nicht auf
        // den (bereits geclippten) Gradienten und nicht auf die Biases.
        if (weightDecay > 0.0) weights = weights.subtract(weights.multiply(lr * weightDecay));
        for(int i = 0; i < biases.length; i++) {
            biases[i] -= lr*grad_biases[i];
        }
        return grad_input;


    }
    // Wahrscheinlichkeiten zwischen 0 und 1
    public static double[] softmax(double[] z) {
        double[] sum = new double[z.length];
        double denominator = 0.0;
        // Über alle rüber
        for (double v : z) {
            denominator += Math.pow(Math.E, v);
        }
        for(int i = 0; i < z.length; i++) {
            sum[i] = Math.pow(Math.E, z[i]) / denominator;
        }
        return sum;

    }
    public void copy_weights_from(Layer source) {
        double[][] src = source.weights.getValues();
        double[][] cpy = new double[src.length][src[0].length];
        for(int i = 0; i < src.length; i++) {
            cpy[i] = src[i].clone();
        }
        this.weights = new Matrix(cpy);
        this.biases = source.biases.clone();

    }

    // Polyak-Averaging: target = tau*source + (1-tau)*target, statt hartem Überschreiben
    // Sanftere, kontinuierliche Annäherung des Target-Netzes an das Online-Netz
    public void soft_update_from(Layer source, double tau) {
        double[][] src_w = source.weights.getValues();
        double[][] own_w = this.weights.getValues();
        double[][] result = new double[own_w.length][own_w[0].length];
        for(int i = 0; i < result.length; i++) {
            for(int j = 0; j < result[0].length; j++) {
                result[i][j] = tau * src_w[i][j] + (1 - tau) * own_w[i][j];
            }
        }
        this.weights = new Matrix(result);

        double[] src_b = source.biases;
        for(int i = 0; i < biases.length; i++) {
            biases[i] = tau * src_b[i] + (1 - tau) * biases[i];
        }
    }




}
