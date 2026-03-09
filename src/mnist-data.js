/**
 * MNIST Data Loader for TensorFlow.js
 * Based on TensorFlow.js examples
 */

const MNIST_IMAGES_SPRITE_PATH =
    'https://storage.googleapis.com/learnjs-data/model-builder/mnist_images.png';
const MNIST_LABELS_PATH =
    'https://storage.googleapis.com/learnjs-data/model-builder/mnist_labels_uint8';

const IMAGE_SIZE = 784;  // 28 * 28
const NUM_CLASSES = 10;
const NUM_DATASET_ELEMENTS = 65000;
const NUM_TRAIN_ELEMENTS = 55000;
const NUM_TEST_ELEMENTS = NUM_DATASET_ELEMENTS - NUM_TRAIN_ELEMENTS;

class MnistData {
    constructor() {
        this.shuffledTrainIndex = 0;
        this.shuffledTestIndex = 0;
    }

    async load(onProgress) {
        // Load images
        const img = new Image();
        const canvas = document.createElement('canvas');
        const ctx = canvas.getContext('2d');

        const imgRequest = new Promise((resolve, reject) => {
            img.crossOrigin = '';
            img.onload = () => {
                img.width = img.naturalWidth;
                img.height = img.naturalHeight;

                const datasetBytesBuffer = new ArrayBuffer(NUM_DATASET_ELEMENTS * IMAGE_SIZE * 4);
                const chunkSize = 5000;
                canvas.width = img.width;
                canvas.height = chunkSize;

                for (let i = 0; i < NUM_DATASET_ELEMENTS / chunkSize; i++) {
                    const datasetBytesView = new Float32Array(
                        datasetBytesBuffer, i * IMAGE_SIZE * chunkSize * 4,
                        IMAGE_SIZE * chunkSize);
                    ctx.drawImage(
                        img, 0, i * chunkSize, img.width, chunkSize, 0, 0, img.width, chunkSize);

                    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);

                    for (let j = 0; j < imageData.data.length / 4; j++) {
                        datasetBytesView[j] = imageData.data[j * 4] / 255;
                    }

                    if (onProgress) {
                        onProgress('images', (i + 1) / (NUM_DATASET_ELEMENTS / chunkSize));
                    }
                }
                this.datasetImages = new Float32Array(datasetBytesBuffer);
                resolve();
            };
            img.onerror = reject;
            img.src = MNIST_IMAGES_SPRITE_PATH;
        });

        // Load labels (one-hot encoded, 10 bytes per label)
        const labelsRequest = fetch(MNIST_LABELS_PATH)
            .then(response => response.arrayBuffer())
            .then(buffer => {
                const oneHotLabels = new Uint8Array(buffer);
                // Convert one-hot to class indices
                this.datasetLabels = new Uint8Array(NUM_DATASET_ELEMENTS);
                for (let i = 0; i < NUM_DATASET_ELEMENTS; i++) {
                    for (let j = 0; j < 10; j++) {
                        if (oneHotLabels[i * 10 + j] === 1) {
                            this.datasetLabels[i] = j;
                            break;
                        }
                    }
                }
                if (onProgress) {
                    onProgress('labels', 1);
                }
            });

        await Promise.all([imgRequest, labelsRequest]);

        // Create shuffled indices
        this.trainIndices = tf.util.createShuffledIndices(NUM_TRAIN_ELEMENTS);
        this.testIndices = tf.util.createShuffledIndices(NUM_TEST_ELEMENTS);

        // Slice the images and labels into train and test sets
        this.trainImages = this.datasetImages.slice(0, IMAGE_SIZE * NUM_TRAIN_ELEMENTS);
        this.testImages = this.datasetImages.slice(IMAGE_SIZE * NUM_TRAIN_ELEMENTS);
        this.trainLabels = this.datasetLabels.slice(0, NUM_TRAIN_ELEMENTS);
        this.testLabels = this.datasetLabels.slice(NUM_TRAIN_ELEMENTS);
    }

    nextTrainBatch(batchSize) {
        return this.nextBatch(
            batchSize, [this.trainImages, this.trainLabels], () => {
                this.shuffledTrainIndex =
                    (this.shuffledTrainIndex + 1) % this.trainIndices.length;
                return this.trainIndices[this.shuffledTrainIndex];
            });
    }

    nextTestBatch(batchSize) {
        return this.nextBatch(
            batchSize, [this.testImages, this.testLabels], () => {
                this.shuffledTestIndex =
                    (this.shuffledTestIndex + 1) % this.testIndices.length;
                return this.testIndices[this.shuffledTestIndex];
            });
    }

    nextBatch(batchSize, data, index) {
        const batchImagesArray = new Float32Array(batchSize * IMAGE_SIZE);
        const batchLabelsArray = new Uint8Array(batchSize * NUM_CLASSES);

        for (let i = 0; i < batchSize; i++) {
            const idx = index();

            const image = data[0].slice(idx * IMAGE_SIZE, idx * IMAGE_SIZE + IMAGE_SIZE);
            batchImagesArray.set(image, i * IMAGE_SIZE);

            const label = data[1][idx];
            batchLabelsArray[i * NUM_CLASSES + label] = 1;
        }

        const xs = tf.tensor2d(batchImagesArray, [batchSize, IMAGE_SIZE]);
        const labels = tf.tensor2d(batchLabelsArray, [batchSize, NUM_CLASSES]);

        return { xs: xs.reshape([batchSize, 28, 28, 1]), labels };
    }

    getTrainData() {
        const xs = tf.tensor4d(
            this.trainImages,
            [this.trainImages.length / IMAGE_SIZE, 28, 28, 1]);
        const labels = tf.oneHot(
            tf.tensor1d(this.trainLabels, 'int32'), NUM_CLASSES);
        return { xs, labels };
    }

    getTestData() {
        const xs = tf.tensor4d(
            this.testImages,
            [this.testImages.length / IMAGE_SIZE, 28, 28, 1]);
        const labels = tf.oneHot(
            tf.tensor1d(this.testLabels, 'int32'), NUM_CLASSES);
        return { xs, labels };
    }
}

window.MnistData = MnistData;
