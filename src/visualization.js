/**
 * Visualization utilities for CNN feature maps and filters
 */

class CNNVisualization {
    constructor() {
        this.featureGridEl = document.getElementById('feature-grid');
        this.filterGridEl = document.getElementById('filter-grid');
        this.convInputCanvas = document.getElementById('conv-input-canvas');
        this.convFilterCanvas = document.getElementById('conv-filter-canvas');
        this.convOutputValue = document.getElementById('conv-output-value');

        this.selectedFeatureIndex = 0;
        this.currentLayer = 'conv1';
        this.animationId = null;
    }

    /**
     * Draw feature maps for a specific layer
     * @param {tf.Tensor} layerOutput - 4D tensor [1, height, width, channels]
     * @param {string} layerName - Name of the layer
     */
    async drawFeatureMaps(layerOutput, layerName) {
        this.featureGridEl.innerHTML = '';

        const data = await layerOutput.data();
        const shape = layerOutput.shape; // [1, H, W, C]
        const height = shape[1];
        const width = shape[2];
        const channels = shape[3];

        // Find min/max for normalization
        let min = Infinity, max = -Infinity;
        for (let i = 0; i < data.length; i++) {
            if (data[i] < min) min = data[i];
            if (data[i] > max) max = data[i];
        }
        const range = max - min || 1;

        for (let c = 0; c < channels; c++) {
            const canvas = document.createElement('canvas');
            canvas.width = width;
            canvas.height = height;
            canvas.title = `Feature Map ${c + 1}`;
            canvas.dataset.index = c;

            const ctx = canvas.getContext('2d');
            const imageData = ctx.createImageData(width, height);

            for (let y = 0; y < height; y++) {
                for (let x = 0; x < width; x++) {
                    const idx = y * width * channels + x * channels + c;
                    const value = (data[idx] - min) / range;
                    const pixelIdx = (y * width + x) * 4;

                    // Use colormap (viridis-like)
                    const color = this._valueToColor(value);
                    imageData.data[pixelIdx] = color.r;
                    imageData.data[pixelIdx + 1] = color.g;
                    imageData.data[pixelIdx + 2] = color.b;
                    imageData.data[pixelIdx + 3] = 255;
                }
            }

            ctx.putImageData(imageData, 0, 0);

            // Scale up for visibility
            const displayCanvas = document.createElement('canvas');
            const scale = Math.max(2, Math.floor(60 / Math.max(width, height)));
            displayCanvas.width = width * scale;
            displayCanvas.height = height * scale;
            displayCanvas.dataset.index = c;
            displayCanvas.dataset.layer = layerName;

            const displayCtx = displayCanvas.getContext('2d');
            displayCtx.imageSmoothingEnabled = false;
            displayCtx.drawImage(canvas, 0, 0, displayCanvas.width, displayCanvas.height);

            // Add click handler
            displayCanvas.addEventListener('click', () => {
                this._selectFeatureMap(c);
            });

            if (c === this.selectedFeatureIndex) {
                displayCanvas.classList.add('selected');
            }

            this.featureGridEl.appendChild(displayCanvas);
        }
    }

    /**
     * Draw filter weights for a convolutional layer
     * @param {Object} weights - {kernels, biases} from CNNModel
     * @param {string} layerName - Name of the layer
     */
    async drawFilters(weights, layerName) {
        this.filterGridEl.innerHTML = '';

        const kernels = weights.kernels;
        const data = await kernels.data();
        const shape = kernels.shape; // [H, W, inputC, outputC]
        const kHeight = shape[0];
        const kWidth = shape[1];
        const inputChannels = shape[2];
        const outputChannels = shape[3];

        // Find min/max for normalization
        let min = Infinity, max = -Infinity;
        for (let i = 0; i < data.length; i++) {
            if (data[i] < min) min = data[i];
            if (data[i] > max) max = data[i];
        }
        const range = max - min || 1;

        for (let oc = 0; oc < outputChannels; oc++) {
            const canvas = document.createElement('canvas');
            const scale = 15;
            canvas.width = kWidth * scale;
            canvas.height = kHeight * scale;
            canvas.title = `Filter ${oc + 1}`;
            canvas.dataset.index = oc;
            canvas.dataset.layer = layerName;

            const ctx = canvas.getContext('2d');

            for (let y = 0; y < kHeight; y++) {
                for (let x = 0; x < kWidth; x++) {
                    // Average across input channels for visualization
                    let sum = 0;
                    for (let ic = 0; ic < inputChannels; ic++) {
                        const idx = y * kWidth * inputChannels * outputChannels +
                                    x * inputChannels * outputChannels +
                                    ic * outputChannels + oc;
                        sum += data[idx];
                    }
                    const value = (sum / inputChannels - min) / range;
                    const color = this._valueToColor(value);

                    ctx.fillStyle = `rgb(${color.r}, ${color.g}, ${color.b})`;
                    ctx.fillRect(x * scale, y * scale, scale, scale);
                }
            }

            // Add grid lines
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
            ctx.lineWidth = 1;
            for (let i = 0; i <= kWidth; i++) {
                ctx.beginPath();
                ctx.moveTo(i * scale, 0);
                ctx.lineTo(i * scale, kHeight * scale);
                ctx.stroke();
            }
            for (let i = 0; i <= kHeight; i++) {
                ctx.beginPath();
                ctx.moveTo(0, i * scale);
                ctx.lineTo(kWidth * scale, i * scale);
                ctx.stroke();
            }

            // Add click handler
            canvas.addEventListener('click', () => {
                this._selectFilter(oc, layerName);
            });

            if (oc === this.selectedFeatureIndex) {
                canvas.classList.add('selected');
            }

            this.filterGridEl.appendChild(canvas);
        }
    }

    /**
     * Animate convolution operation
     * @param {tf.Tensor} input - Input tensor 28x28x1
     * @param {Object} weights - Filter weights
     * @param {number} filterIndex - Which filter to visualize
     */
    async animateConvolution(input, weights, filterIndex = 0) {
        if (this.animationId) {
            cancelAnimationFrame(this.animationId);
        }

        const inputData = await input.data();
        const kernelData = await weights.kernels.data();
        const kernelShape = weights.kernels.shape;

        const kH = kernelShape[0];
        const kW = kernelShape[1];
        const inputC = kernelShape[2];
        const outputC = kernelShape[3];

        const inputH = 28;
        const inputW = 28;

        let posX = 0;
        let posY = 0;

        const animate = () => {
            // Draw input patch
            this._drawInputPatch(inputData, inputH, inputW, posX, posY, kW, kH);

            // Draw filter
            this._drawFilter(kernelData, kH, kW, inputC, outputC, filterIndex);

            // Calculate and display output value
            const outputValue = this._calculateConvValue(
                inputData, inputH, inputW,
                kernelData, kH, kW, inputC, outputC,
                posX, posY, filterIndex
            );
            this.convOutputValue.textContent = outputValue.toFixed(3);

            // Move to next position
            posX++;
            if (posX > inputW - kW) {
                posX = 0;
                posY++;
            }
            if (posY > inputH - kH) {
                posY = 0;
                posX = 0;
            }

            if (document.getElementById('auto-play').checked) {
                this.animationId = setTimeout(() => {
                    requestAnimationFrame(animate);
                }, 100);
            }
        };

        animate();
    }

    /**
     * Draw input patch on canvas
     */
    _drawInputPatch(inputData, inputH, inputW, posX, posY, kW, kH) {
        const canvas = this.convInputCanvas;
        const ctx = canvas.getContext('2d');
        const cellSize = Math.floor(canvas.width / kW);

        ctx.fillStyle = '#000';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        for (let y = 0; y < kH; y++) {
            for (let x = 0; x < kW; x++) {
                const inputIdx = (posY + y) * inputW + (posX + x);
                const value = inputData[inputIdx] || 0;
                const intensity = Math.floor(value * 255);

                ctx.fillStyle = `rgb(${intensity}, ${intensity}, ${intensity})`;
                ctx.fillRect(x * cellSize, y * cellSize, cellSize - 1, cellSize - 1);

                // Show value
                ctx.fillStyle = intensity > 128 ? '#000' : '#fff';
                ctx.font = '10px monospace';
                ctx.textAlign = 'center';
                ctx.fillText(
                    value.toFixed(1),
                    x * cellSize + cellSize / 2,
                    y * cellSize + cellSize / 2 + 4
                );
            }
        }
    }

    /**
     * Draw filter weights on canvas
     */
    _drawFilter(kernelData, kH, kW, inputC, outputC, filterIndex) {
        const canvas = this.convFilterCanvas;
        const ctx = canvas.getContext('2d');
        const cellSize = Math.floor(canvas.width / kW);

        ctx.fillStyle = '#000';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        // Find min/max for this filter
        let min = Infinity, max = -Infinity;
        for (let y = 0; y < kH; y++) {
            for (let x = 0; x < kW; x++) {
                for (let ic = 0; ic < inputC; ic++) {
                    const idx = y * kW * inputC * outputC + x * inputC * outputC + ic * outputC + filterIndex;
                    const val = kernelData[idx];
                    if (val < min) min = val;
                    if (val > max) max = val;
                }
            }
        }
        const range = max - min || 1;

        for (let y = 0; y < kH; y++) {
            for (let x = 0; x < kW; x++) {
                let sum = 0;
                for (let ic = 0; ic < inputC; ic++) {
                    const idx = y * kW * inputC * outputC + x * inputC * outputC + ic * outputC + filterIndex;
                    sum += kernelData[idx];
                }
                const value = sum / inputC;
                const normalized = (value - min) / range;
                const color = this._valueToColor(normalized);

                ctx.fillStyle = `rgb(${color.r}, ${color.g}, ${color.b})`;
                ctx.fillRect(x * cellSize, y * cellSize, cellSize - 1, cellSize - 1);

                // Show value
                ctx.fillStyle = normalized > 0.5 ? '#000' : '#fff';
                ctx.font = '10px monospace';
                ctx.textAlign = 'center';
                ctx.fillText(
                    value.toFixed(2),
                    x * cellSize + cellSize / 2,
                    y * cellSize + cellSize / 2 + 4
                );
            }
        }
    }

    /**
     * Calculate convolution output value
     */
    _calculateConvValue(inputData, inputH, inputW, kernelData, kH, kW, inputC, outputC, posX, posY, filterIndex) {
        let sum = 0;
        for (let y = 0; y < kH; y++) {
            for (let x = 0; x < kW; x++) {
                const inputIdx = (posY + y) * inputW + (posX + x);
                const inputVal = inputData[inputIdx] || 0;

                for (let ic = 0; ic < inputC; ic++) {
                    const kernelIdx = y * kW * inputC * outputC + x * inputC * outputC + ic * outputC + filterIndex;
                    const kernelVal = kernelData[kernelIdx];
                    sum += inputVal * kernelVal;
                }
            }
        }
        return Math.max(0, sum); // ReLU
    }

    /**
     * Convert value (0-1) to color using viridis-like colormap
     */
    _valueToColor(value) {
        // Simple blue-green-yellow colormap
        const v = Math.max(0, Math.min(1, value));

        if (v < 0.5) {
            const t = v * 2;
            return {
                r: Math.floor(30 + t * 30),
                g: Math.floor(30 + t * 150),
                b: Math.floor(100 + t * 50)
            };
        } else {
            const t = (v - 0.5) * 2;
            return {
                r: Math.floor(60 + t * 195),
                g: Math.floor(180 + t * 75),
                b: Math.floor(150 - t * 100)
            };
        }
    }

    /**
     * Select a feature map
     */
    _selectFeatureMap(index) {
        this.selectedFeatureIndex = index;

        // Update UI
        document.querySelectorAll('.feature-grid canvas').forEach((c, i) => {
            c.classList.toggle('selected', i === index);
        });
        document.querySelectorAll('.filter-grid canvas').forEach((c, i) => {
            c.classList.toggle('selected', i === index);
        });

        // Trigger event for app.js
        document.dispatchEvent(new CustomEvent('featureMapSelected', {
            detail: { index }
        }));
    }

    /**
     * Select a filter
     */
    _selectFilter(index, layerName) {
        this.selectedFeatureIndex = index;

        // Update UI
        document.querySelectorAll('.filter-grid canvas').forEach((c, i) => {
            c.classList.toggle('selected', i === index);
        });
        document.querySelectorAll('.feature-grid canvas').forEach((c, i) => {
            c.classList.toggle('selected', i === index);
        });

        // Trigger event for app.js
        document.dispatchEvent(new CustomEvent('filterSelected', {
            detail: { index, layerName }
        }));
    }

    /**
     * Stop animation
     */
    stopAnimation() {
        if (this.animationId) {
            cancelAnimationFrame(this.animationId);
            clearTimeout(this.animationId);
            this.animationId = null;
        }
    }
}

// Export for global use
window.CNNVisualization = CNNVisualization;
