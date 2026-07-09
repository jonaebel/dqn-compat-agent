package nn.core;

import nn.core.Layer;
import nn.math.Matrix;
import nn.math.activationFunctions.ActivationFunction;
import nn.math.lossFunctions.LossFunction;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;

public class NeuronalNetwork {

    private Layer[] network;

    public NeuronalNetwork(int[] structure, int inputs, ActivationFunction[] activation_functions) { // Inputs sind hier die Werte des ersten Layers
        network = new Layer[structure.length];
        int dimensions = inputs;
        for(int i = 0; i < structure.length; i++) { // Initialisierung von allen Layern
            network[i] = new Layer(structure[i],dimensions,activation_functions[i]);
            dimensions = structure[i];
        }
    }

    public double[][] feed_forward(double[][] inputs) {
        Matrix result = new Matrix(inputs);
        for(Layer layer : network) result = layer.feed_forward(result);
        return result.getValues();
    }

    /** Single-sample inference (e.g. live decision-making outside training). */
    public double[] feed_forward(double[] inputs) {
        return feed_forward(new double[][]{inputs})[0];
    }

    public void train(double[][] inputs, double[][] targets, double lr, LossFunction loss_function) {
        train(inputs, targets, lr, loss_function, 0.0);
    }

    public void train(double[][] inputs, double[][] targets, double lr, LossFunction loss_function, double weightDecay) {

        // 1. Forward pass
        //double[] prediction = feed_forward(inputs);
        Matrix prediction = new Matrix(inputs);
        for(Layer layer : network) prediction = layer.feed_forward(prediction);
        // richtiges Ergebnis
        Matrix gradients = loss_function.gradient(prediction,new Matrix(targets));

        // 2. Gradientenberechnung sind ableitungen von Losses
        // Jedes Neuron hat ein eingen Gradient

        // double[] gradients = crossEntropyLossDerivative(prediction, actual);

        // 3. Gewichte updaten:
        for(int i = network.length-1; i >= 0; i--) gradients = network[i].backpropagation(gradients, lr, weightDecay);



    }
    // Loss berechnung
    public double crossEntropyLoss(double[] predicted, double[] actual) {
        // Summe berechnen
        double cel = 0.0;

        for(int i = 0; i < predicted.length; i++) {
            cel += actual[i] * Math.log(predicted[i]);
        }
        return -cel;
    }

    public double[] crossEntropyLossDerivative(double[] predicted, double[] actual) {
        double[] sum = new double[predicted.length];
        for(int i = 0; i < sum.length; i++) sum[i] = predicted[i] - actual[i];
        return sum;
    }
    public void copy_weights_from(NeuronalNetwork source) {
        for(int i = 0; i < network.length; i++) {
            network[i].copy_weights_from(source.network[i]);
        }


    }
    public void soft_update_from(NeuronalNetwork source, double tau) {
        for(int i = 0; i < network.length; i++) {
            network[i].soft_update_from(source.network[i], tau);
        }
    }
    public void save(String path) throws IOException {
        try (DataOutputStream dos = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(path)))) {
            dos.writeInt(network.length);
            for (Layer layer : network)
                layer.save(dos);
        }
    }

    public void load_weights(String path) throws IOException {
        load_weights(new FileInputStream(path));
    }

    /** Loads weights from any stream, e.g. a classpath resource inside the shipped JAR. */
    public void load_weights(InputStream in) throws IOException {
        try (DataInputStream dis = new DataInputStream(new BufferedInputStream(in))) {
            int n = dis.readInt();
            if (n != network.length) throw new IOException("Layer count mismatch");
            for (Layer layer : network)
                layer.load(dis);
        }
    }


}
