# アーキテクチャドキュメント

## ディレクトリ構成

```
cnn-feature-viz/
├── PROMPT.md              # 要求仕様
├── README.md              # プロジェクト概要
├── CONVERSATION.md        # 開発対話ログ
├── Dockerfile             # コンテナイメージ定義
├── docker-compose.yml     # コンテナ実行設定
├── .gitignore             # Git除外設定
├── doc/                   # ドキュメント
│   └── architecture.md    # 本ファイル
└── src/                   # ソースコード
    ├── index.html         # メインページ
    ├── summary.html       # プロンプト要約ページ
    ├── style.css          # スタイルシート
    ├── app.js             # アプリケーションメインロジック
    ├── cnn-model.js       # TensorFlow.js CNNモデル
    └── visualization.js   # 可視化ユーティリティ
```

## 使用ライブラリ一覧

| ライブラリ | バージョン | 用途 |
|-----------|-----------|------|
| TensorFlow.js | 4.17.0 | CNNモデルの構築・推論 |
| Nginx | alpine | 静的ファイル配信 |

その他はバニラJavaScript（外部ライブラリなし）

## コンテナレベルのデータフロー

```mermaid
flowchart LR
    subgraph Host["ホスト環境"]
        Browser["ブラウザ"]
    end

    subgraph Docker["Docker"]
        Nginx["Nginx<br>:80"]
    end

    Browser -->|"HTTP :8888"| Nginx
    Nginx -->|"HTML/CSS/JS"| Browser
```

## モジュールレベルのデータフロー

```mermaid
flowchart TB
    subgraph Frontend["ブラウザ (src/)"]
        subgraph UI["index.html"]
            DrawCanvas["手書きCanvas"]
            LayerTabs["層選択タブ"]
            FeatureGrid["特徴マップ表示"]
            FilterGrid["フィルタ表示"]
            ConvDemo["畳み込みデモ"]
        end

        subgraph Logic["JavaScript"]
            App["app.js<br>メインロジック"]
            CNNModel["cnn-model.js<br>TensorFlow.js"]
            Viz["visualization.js<br>描画処理"]
        end
    end

    DrawCanvas -->|"手書き入力"| App
    LayerTabs -->|"層選択イベント"| App
    App -->|"入力テンソル"| CNNModel
    CNNModel -->|"層出力/フィルタ重み"| App
    App -->|"可視化データ"| Viz
    Viz -->|"Canvas描画"| FeatureGrid
    Viz -->|"Canvas描画"| FilterGrid
    Viz -->|"アニメーション"| ConvDemo
```

## CNNモデル構造

```mermaid
flowchart LR
    Input["入力<br>28×28×1"] --> Conv1["Conv2D<br>3×3, 16filters<br>ReLU"]
    Conv1 --> Pool1["MaxPool<br>2×2"]
    Pool1 --> Conv2["Conv2D<br>3×3, 32filters<br>ReLU"]
    Conv2 --> Pool2["MaxPool<br>2×2"]
    Pool2 --> Flatten["Flatten"]
    Flatten --> Dense1["Dense<br>64 units<br>ReLU"]
    Dense1 --> Dropout["Dropout<br>0.25"]
    Dropout --> Dense2["Dense<br>10 units<br>Softmax"]
    Dense2 --> Output["出力<br>0-9"]
```

## 各層の出力サイズ

| 層 | 出力サイズ | 説明 |
|----|-----------|------|
| Input | 28×28×1 | グレースケール入力 |
| Conv1 | 26×26×16 | 3×3フィルタ適用 |
| Pool1 | 13×13×16 | 2×2 Max Pooling |
| Conv2 | 11×11×32 | 3×3フィルタ適用 |
| Pool2 | 5×5×32 | 2×2 Max Pooling |
| Flatten | 800 | 5×5×32 = 800 |
| Dense1 | 64 | 隠れ層 |
| Output | 10 | 数字0-9の確率 |

## フィルタの初期化

Conv1層のフィルタは教育目的で以下のパターンで初期化：

1. 水平エッジ検出
2. 垂直エッジ検出
3. 対角エッジ検出（左上-右下）
4. 対角エッジ検出（右上-左下）
5. 中央検出（ラプラシアン風）
6. ぼかし（平均化）
7. シャープ化
8. エンボス

## イベントフロー

```mermaid
sequenceDiagram
    participant User as ユーザー
    participant Canvas as DrawCanvas
    participant App as app.js
    participant Model as CNNModel
    participant Viz as Visualization

    User->>Canvas: 手書き入力
    Canvas->>App: mouseup/touchend
    App->>App: getInputTensor()
    App->>Model: getLayerOutput()
    Model-->>App: 特徴マップテンソル
    App->>Model: getFilterWeights()
    Model-->>App: フィルタ重みテンソル
    App->>Viz: drawFeatureMaps()
    App->>Viz: drawFilters()
    Viz->>Canvas: Canvas描画

    User->>App: 「認識」ボタン
    App->>Model: predict()
    Model-->>App: 分類結果
    App->>User: 認識結果表示
```
