# 求職者デミス求職者モジュール（Layer0）

## 1. 概要 (Overview)
「求職者デミス求職者モジュール（Layer0）」は、数理統計とLLMセマンティック解析を融合させた自律型エージェント基盤（Agentic AI）である。
既存の採用スクリーニングシステムが評価対象外としてきた非構造化データ（自作小説、エッセイ、趣味の創作テキスト等）や履歴書を解析し、記述者の潜在的な「能力5軸」および「感情5軸（喜怒哀楽愛）」を抽出する。さらに、抽出したデータを日本の労働人口統計に基づく1000人の仮想母集団に突入させ、相対的な偏差値と分布をアスキーグラフィックでリアルタイムに可視化する。


## 2. デモ (Demo)
* **稼働URL**: `https://demis-layer0-f4bbayfrcvggfsf9.chilecentral-01.azurewebsites.net`


## 3. システムアーキテクチャ (Architecture)
本システムは、UI非依存の実行環境（Azure Functions / Durable Functions等）への移行を前提とした疎結合設計を採用している。

* **実行基盤**: Azure App Service (Linux) / Streamlit
* **AI推論エンジン**: Microsoft Foundry (Azure OpenAI Service)
* **テキストパーサー**: `pdfplumber` (マルチエンコーディング・フォールバック対応)
* **数理演算**: `numpy`

```mermaid
graph TD
    A[ユーザー入力: 履歴書/自作小説] -->|PDF/TXT| B(マルチエンコーディング・パーサー)
    B --> C{15000文字超過判定}
    C -->|Yes| D[トリミング + ペナルティプロンプト注入]
    C -->|No| E[標準テキストバッファ]
    D --> F[Azure OpenAI Service]
    E --> F
    F -->|構造化JSON| G[数理人口シミュレータ: 1000人モデル]
    H[日本労働人口統計データ] --> G
    G --> I[分布可視化 / 偏差値算出]
    G --> J[標準シリアライズデータ出力]
