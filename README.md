# CNN Feature Visualization

畳み込みニューラルネットワーク（CNN）の特徴抽出プロセスを可視化するWebアプリケーション

## Overview

このアプリケーションは、CNNが画像から特徴を抽出する仕組みを視覚的に理解するためのインタラクティブなツールです。手書き数字（0-9）を入力し、各層でどのような特徴が検出されているかをリアルタイムで確認できます。

## Quick Start

```bash
docker compose up -d
```

ブラウザで http://localhost:8888 にアクセス

## Features

- **手書き入力**: マウスやタッチで数字を描画
- **サンプル画像**: 0-9のプリセット数字を選択
- **特徴マップ表示**: 各畳み込み層の出力を可視化
- **フィルタの重み**: 学習されたフィルタ（エッジ検出など）を表示
- **畳み込み演算アニメーション**: フィルタがスライドする様子を可視化

## Architecture

```
Input(28x28) → Conv1(8) → Pool1 → Conv2(16) → Pool2 → FC(10)
```

## Tech Stack

- HTML / CSS / JavaScript (Vanilla)
- TensorFlow.js
- Canvas 2D API
- Docker / Nginx

## License

MIT
