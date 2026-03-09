/**
 * CNN Model for MNIST digit recognition
 * Architecture: Input(28x28) -> Conv1(8) -> Pool1 -> Conv2(16) -> Pool2 -> FC(10)
 */

class CNNModel {
    constructor() {
        this.model = null;
        this.layerModels = {};
        this.isLoaded = false;
    }

    /**
     * Build the CNN model
     */
    async build() {
        const model = tf.sequential();

        // Conv1: 3x3 filters, 16 channels
        model.add(tf.layers.conv2d({
            inputShape: [28, 28, 1],
            kernelSize: 3,
            filters: 16,
            activation: 'relu',
            kernelInitializer: 'heNormal',
            name: 'conv1'
        }));

        // Pool1: 2x2 max pooling
        model.add(tf.layers.maxPooling2d({
            poolSize: [2, 2],
            name: 'pool1'
        }));

        // Conv2: 3x3 filters, 32 channels
        model.add(tf.layers.conv2d({
            kernelSize: 3,
            filters: 32,
            activation: 'relu',
            kernelInitializer: 'heNormal',
            name: 'conv2'
        }));

        // Pool2: 2x2 max pooling
        model.add(tf.layers.maxPooling2d({
            poolSize: [2, 2],
            name: 'pool2'
        }));

        // Flatten
        model.add(tf.layers.flatten({
            name: 'flatten'
        }));

        // Dense hidden layer
        model.add(tf.layers.dense({
            units: 64,
            activation: 'relu',
            name: 'dense1'
        }));

        // Dropout for regularization
        model.add(tf.layers.dropout({
            rate: 0.25,
            name: 'dropout'
        }));

        // Dense output layer
        model.add(tf.layers.dense({
            units: 10,
            activation: 'softmax',
            name: 'output'
        }));

        model.compile({
            optimizer: tf.train.adam(0.001),
            loss: 'categoricalCrossentropy',
            metrics: ['accuracy']
        });

        this.model = model;
        this._createLayerModels();

        return model;
    }

    /**
     * Create intermediate models for layer outputs
     */
    _createLayerModels() {
        const layerNames = ['conv1', 'pool1', 'conv2', 'pool2'];

        for (const layerName of layerNames) {
            const layer = this.model.getLayer(layerName);
            if (layer) {
                this.layerModels[layerName] = tf.model({
                    inputs: this.model.inputs,
                    outputs: layer.output
                });
            }
        }
    }

    /**
     * Train the model on MNIST data
     * @param {MnistData} data - MNIST data object
     * @param {Function} onProgress - Progress callback
     */
    async train(data, onProgress) {
        const BATCH_SIZE = 128;
        const TRAIN_BATCHES = 200;

        for (let i = 0; i < TRAIN_BATCHES; i++) {
            const batch = data.nextTrainBatch(BATCH_SIZE);

            const history = await this.model.fit(batch.xs, batch.labels, {
                batchSize: BATCH_SIZE,
                epochs: 1,
                shuffle: true,
                verbose: 0
            });

            const loss = history.history.loss[0];
            const accuracy = history.history.acc ? history.history.acc[0] : 0;

            if (onProgress) {
                onProgress({
                    batch: i + 1,
                    totalBatches: TRAIN_BATCHES,
                    loss: loss,
                    accuracy: accuracy
                });
            }

            batch.xs.dispose();
            batch.labels.dispose();

            // Allow UI to update
            await tf.nextFrame();
        }

        // Recreate layer models after training
        this._createLayerModels();
        this.isLoaded = true;
    }

    /**
     * Evaluate model accuracy
     * @param {MnistData} data - MNIST data object
     */
    async evaluate(data) {
        const testBatch = data.nextTestBatch(1000);
        const predictions = this.model.predict(testBatch.xs);
        const predLabels = predictions.argMax(-1);
        const trueLabels = testBatch.labels.argMax(-1);

        const correct = predLabels.equal(trueLabels).sum();
        const accuracy = (await correct.data())[0] / 1000;

        testBatch.xs.dispose();
        testBatch.labels.dispose();
        predictions.dispose();
        predLabels.dispose();
        trueLabels.dispose();
        correct.dispose();

        return accuracy;
    }

    /**
     * Predict digit from input tensor
     * @param {tf.Tensor} inputTensor - 28x28x1 tensor
     * @returns {Object} - prediction result with class and probabilities
     */
    async predict(inputTensor) {
        const batched = inputTensor.expandDims(0);
        const predictions = this.model.predict(batched);
        const probabilities = await predictions.data();
        const predictedClass = await predictions.argMax(-1).data();

        batched.dispose();
        predictions.dispose();

        return {
            class: predictedClass[0],
            probabilities: Array.from(probabilities)
        };
    }

    /**
     * Get intermediate layer output
     * @param {string} layerName - Name of the layer
     * @param {tf.Tensor} inputTensor - 28x28x1 tensor
     * @returns {tf.Tensor} - Layer output tensor
     */
    async getLayerOutput(layerName, inputTensor) {
        if (!this.layerModels[layerName]) {
            throw new Error(`Layer ${layerName} not found`);
        }

        const batched = inputTensor.expandDims(0);
        const output = this.layerModels[layerName].predict(batched);
        batched.dispose();

        return output;
    }

    /**
     * Get filter weights for a convolutional layer
     * @param {string} layerName - Name of the conv layer
     * @returns {Object} - Filter weights and biases
     */
    getFilterWeights(layerName) {
        const layer = this.model.getLayer(layerName);
        if (!layer) {
            throw new Error(`Layer ${layerName} not found`);
        }

        const [kernels, biases] = layer.getWeights();
        return { kernels, biases };
    }

    /**
     * Get model summary info
     */
    getSummary() {
        const layers = [];
        this.model.layers.forEach(layer => {
            layers.push({
                name: layer.name,
                outputShape: layer.outputShape,
                params: layer.countParams()
            });
        });
        return layers;
    }

    /**
     * Dispose all tensors
     */
    dispose() {
        if (this.model) {
            this.model.dispose();
        }
        Object.values(this.layerModels).forEach(m => m.dispose());
    }
}

// Export for global use
window.CNNModel = CNNModel;
