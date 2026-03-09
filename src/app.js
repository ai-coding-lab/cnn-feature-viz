/**
 * Main application for CNN Feature Visualization
 */

class App {
    constructor() {
        this.model = null;
        this.visualization = null;
        this.drawCanvas = null;
        this.drawCtx = null;
        this.isDrawing = false;
        this.lastPos = null;
        this.currentLayer = 'conv1';
        this.currentInput = null;

        this.init();
    }

    async init() {
        try {
            // Initialize canvas
            this.setupDrawCanvas();

            // Initialize model
            await this.setupModel();

            // Initialize visualization
            this.visualization = new CNNVisualization();

            // Setup event listeners
            this.setupEventListeners();

            // Generate sample digits
            this.generateSampleDigits();

            // Show completion message briefly
            document.getElementById('loading-status').textContent = '準備完了!';
            await new Promise(r => setTimeout(r, 500));

            // Hide loading overlay
            document.getElementById('loading-overlay').classList.add('hidden');

            // Initial visualization with blank canvas
            this.updateVisualization();
        } catch (error) {
            console.error('Initialization error:', error);
            document.getElementById('loading-status').textContent = 'エラーが発生しました';
            document.getElementById('loading-detail').textContent = error.message;
        }
    }

    setupDrawCanvas() {
        this.drawCanvas = document.getElementById('draw-canvas');
        this.drawCtx = this.drawCanvas.getContext('2d');

        // Set initial background
        this.clearCanvas();

        // Mouse events
        this.drawCanvas.addEventListener('mousedown', (e) => this.startDrawing(e));
        this.drawCanvas.addEventListener('mousemove', (e) => this.draw(e));
        this.drawCanvas.addEventListener('mouseup', () => this.stopDrawing());
        this.drawCanvas.addEventListener('mouseleave', () => this.stopDrawing());

        // Touch events for mobile
        this.drawCanvas.addEventListener('touchstart', (e) => {
            e.preventDefault();
            this.startDrawing(e.touches[0]);
        });
        this.drawCanvas.addEventListener('touchmove', (e) => {
            e.preventDefault();
            this.draw(e.touches[0]);
        });
        this.drawCanvas.addEventListener('touchend', () => this.stopDrawing());
    }

    async setupModel() {
        const statusEl = document.getElementById('loading-status');
        const detailEl = document.getElementById('loading-detail');
        const progressFill = document.getElementById('progress-fill');

        // Build model
        this.model = new CNNModel();
        await this.model.build();

        // Load MNIST data
        statusEl.textContent = 'MNISTデータを読み込み中...';
        const mnistData = new MnistData();
        await mnistData.load((type, progress) => {
            progressFill.style.width = `${progress * 50}%`;
            detailEl.textContent = `${type}: ${Math.round(progress * 100)}%`;
        });

        // Train model
        statusEl.textContent = 'モデルを学習中...';
        await this.model.train(mnistData, (progress) => {
            const percent = (progress.batch / progress.totalBatches) * 100;
            progressFill.style.width = `${50 + percent * 0.5}%`;
            detailEl.textContent = `Batch ${progress.batch}/${progress.totalBatches} - Loss: ${progress.loss.toFixed(4)}`;
        });

        // Evaluate
        const accuracy = await this.model.evaluate(mnistData);
        detailEl.textContent = `学習完了 - 精度: ${(accuracy * 100).toFixed(1)}%`;

        // Save data for sample generation
        this.mnistData = mnistData;
    }

    setupEventListeners() {
        // Clear button
        document.getElementById('clear-btn').addEventListener('click', () => {
            this.clearCanvas();
            this.updateVisualization();
            document.getElementById('result-value').textContent = '-';
        });

        // Predict button
        document.getElementById('predict-btn').addEventListener('click', () => {
            this.predict();
        });

        // Layer tabs
        document.querySelectorAll('.layer-tab').forEach(tab => {
            tab.addEventListener('click', () => {
                document.querySelectorAll('.layer-tab').forEach(t => t.classList.remove('active'));
                tab.classList.add('active');
                this.currentLayer = tab.dataset.layer;
                this.updateVisualization();
            });
        });

        // Architecture layer clicks
        document.querySelectorAll('.arch-layer').forEach(layer => {
            layer.addEventListener('click', () => {
                const layerName = layer.dataset.layer;
                if (['conv1', 'pool1', 'conv2', 'pool2'].includes(layerName)) {
                    document.querySelectorAll('.layer-tab').forEach(t => {
                        t.classList.toggle('active', t.dataset.layer === layerName);
                    });
                    this.currentLayer = layerName;
                    this.updateVisualization();
                }
            });
        });

        // Convolution animation button
        document.getElementById('play-conv-btn').addEventListener('click', () => {
            this.playConvolutionAnimation();
        });

        // Feature map selection event
        document.addEventListener('featureMapSelected', (e) => {
            const filterIndex = e.detail.index;
            this.playConvolutionAnimation(filterIndex);
        });

        // Filter selection event
        document.addEventListener('filterSelected', (e) => {
            const filterIndex = e.detail.index;
            this.playConvolutionAnimation(filterIndex);
        });
    }

    generateSampleDigits() {
        const sampleGrid = document.getElementById('sample-grid');
        sampleGrid.innerHTML = '';

        if (!this.mnistData || !this.mnistData.testLabels) {
            this.generateFallbackDigits();
            return;
        }

        try {
            // Find one sample for each digit from MNIST test data
            const foundDigits = new Set();
            const samples = [];

            for (let i = 0; i < 10000 && foundDigits.size < 10; i++) {
                const label = this.mnistData.testLabels[i];
                if (!foundDigits.has(label)) {
                    foundDigits.add(label);
                    const startIdx = i * 784;
                    const imageData = this.mnistData.testImages.slice(startIdx, startIdx + 784);
                    samples[label] = imageData;
                }
            }

            // Create canvas for each digit
            for (let digit = 0; digit < 10; digit++) {
                const canvas = document.createElement('canvas');
                canvas.width = 28;
                canvas.height = 28;
                const ctx = canvas.getContext('2d');

                const imageData = ctx.createImageData(28, 28);
                const data = samples[digit];

                if (!data) {
                    continue;
                }

                for (let j = 0; j < 784; j++) {
                    const val = Math.floor(data[j] * 255);
                    imageData.data[j * 4] = val;
                    imageData.data[j * 4 + 1] = val;
                    imageData.data[j * 4 + 2] = val;
                    imageData.data[j * 4 + 3] = 255;
                }

                ctx.putImageData(imageData, 0, 0);

                canvas.addEventListener('click', () => {
                    // Copy sample to draw canvas
                    this.drawCtx.fillStyle = '#000';
                    this.drawCtx.fillRect(0, 0, 280, 280);

                    // Scale up sample to draw canvas
                    this.drawCtx.imageSmoothingEnabled = true;
                    this.drawCtx.drawImage(canvas, 0, 0, 280, 280);

                    this.predict();
                });

                sampleGrid.appendChild(canvas);
            }
        } catch (error) {
            this.generateFallbackDigits();
        }
    }

    generateFallbackDigits() {
        const sampleGrid = document.getElementById('sample-grid');
        for (let digit = 0; digit < 10; digit++) {
            const canvas = document.createElement('canvas');
            canvas.width = 28;
            canvas.height = 28;
            const ctx = canvas.getContext('2d');
            ctx.fillStyle = '#000';
            ctx.fillRect(0, 0, 28, 28);
            ctx.fillStyle = '#fff';
            ctx.font = 'bold 20px Arial';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(digit.toString(), 14, 14);

            canvas.addEventListener('click', () => {
                this.drawCtx.fillStyle = '#000';
                this.drawCtx.fillRect(0, 0, 280, 280);
                this.drawCtx.imageSmoothingEnabled = true;
                this.drawCtx.drawImage(canvas, 0, 0, 280, 280);
                this.predict();
            });

            sampleGrid.appendChild(canvas);
        }
    }

    startDrawing(e) {
        this.isDrawing = true;
        const rect = this.drawCanvas.getBoundingClientRect();
        const scaleX = this.drawCanvas.width / rect.width;
        const scaleY = this.drawCanvas.height / rect.height;
        this.lastPos = {
            x: (e.clientX - rect.left) * scaleX,
            y: (e.clientY - rect.top) * scaleY
        };
    }

    draw(e) {
        if (!this.isDrawing) return;

        const rect = this.drawCanvas.getBoundingClientRect();
        const scaleX = this.drawCanvas.width / rect.width;
        const scaleY = this.drawCanvas.height / rect.height;
        const currentPos = {
            x: (e.clientX - rect.left) * scaleX,
            y: (e.clientY - rect.top) * scaleY
        };

        this.drawCtx.beginPath();
        this.drawCtx.strokeStyle = '#fff';
        this.drawCtx.lineWidth = 20;
        this.drawCtx.lineCap = 'round';
        this.drawCtx.lineJoin = 'round';
        this.drawCtx.moveTo(this.lastPos.x, this.lastPos.y);
        this.drawCtx.lineTo(currentPos.x, currentPos.y);
        this.drawCtx.stroke();

        this.lastPos = currentPos;
    }

    stopDrawing() {
        if (this.isDrawing) {
            this.isDrawing = false;
            // Auto-update visualization on draw end
            this.updateVisualization();
        }
    }

    clearCanvas() {
        this.drawCtx.fillStyle = '#000';
        this.drawCtx.fillRect(0, 0, this.drawCanvas.width, this.drawCanvas.height);
    }

    getInputTensor() {
        // Create temporary canvas for downscaling
        const tempCanvas = document.createElement('canvas');
        tempCanvas.width = 28;
        tempCanvas.height = 28;
        const tempCtx = tempCanvas.getContext('2d');

        // Draw scaled down image
        tempCtx.fillStyle = '#000';
        tempCtx.fillRect(0, 0, 28, 28);
        tempCtx.drawImage(this.drawCanvas, 0, 0, 28, 28);

        // Get image data
        const imageData = tempCtx.getImageData(0, 0, 28, 28);
        const data = imageData.data;

        // Convert to grayscale and normalize
        const input = new Float32Array(28 * 28);
        for (let i = 0; i < 28 * 28; i++) {
            // Use red channel (all channels are same for grayscale)
            input[i] = data[i * 4] / 255;
        }

        return tf.tensor3d(input, [28, 28, 1]);
    }

    async predict() {
        const input = this.getInputTensor();
        this.currentInput = input;

        const result = await this.model.predict(input);
        document.getElementById('result-value').textContent = result.class;

        // Update visualization
        await this.updateVisualization();

        // Show confidence
        const confidence = (result.probabilities[result.class] * 100).toFixed(1);
        document.getElementById('result-value').title = `Confidence: ${confidence}%`;
    }

    async updateVisualization() {
        const input = this.getInputTensor();
        this.currentInput = input;

        try {
            // Get layer output
            const layerOutput = await this.model.getLayerOutput(this.currentLayer, input);

            // Draw feature maps
            await this.visualization.drawFeatureMaps(layerOutput, this.currentLayer);

            // Get and draw filters (only for conv layers)
            if (this.currentLayer.startsWith('conv')) {
                const weights = this.model.getFilterWeights(this.currentLayer);
                await this.visualization.drawFilters(weights, this.currentLayer);
            } else {
                // For pooling layers, show the previous conv layer's filters
                const prevLayer = this.currentLayer === 'pool1' ? 'conv1' : 'conv2';
                const weights = this.model.getFilterWeights(prevLayer);
                await this.visualization.drawFilters(weights, prevLayer);
            }

            // Cleanup
            layerOutput.dispose();
        } catch (error) {
            console.error('Visualization error:', error);
        }
    }

    async playConvolutionAnimation(filterIndex = 0) {
        if (!this.currentInput) {
            this.currentInput = this.getInputTensor();
        }

        const convLayer = this.currentLayer.startsWith('conv') ? this.currentLayer : 'conv1';
        const weights = this.model.getFilterWeights(convLayer);

        this.visualization.animateConvolution(this.currentInput, weights, filterIndex);
    }
}

// Initialize app when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.app = new App();
});
