# Cloud-Based Precision Person Tracker
クラウド実行型 高精度人物トラッキングアプリ

## 概要
本アプリケーションは、最先端のAI技術（YOLOv9 + BoT-SORT + SAM2）を組み合わせて、動画内の複数人物を高精度で検出・追跡し、各人物に一意のIDを付与して可視化するWebアプリケーションです。

## 主要機能
- **高精度人物検出**: YOLOv9による最新の物体検出技術
- **堅牢な人物追跡**: BoT-SORTによるオクルージョン対応ID管理
- **精密ROI抽出**: SAM2によるピクセルレベルのセグメンテーション
- **直感的UI**: Gradioベースのシンプルなウェブインターフェース

## 技術アーキテクチャ

### 3段階処理パイプライン
1. **ステージ1: 人物検出** - YOLOv9でフレーム内の全人物を検出
2. **ステージ2: ID関連付け** - BoT-SORTで時系列ID追跡とオクルージョン処理
3. **ステージ3: ROI精密化** - SAM2でピクセルレベルの正確なセグメンテーション

### 技術スタック
- **フロントエンド**: Gradio Web UI
- **バックエンド**: Python 3.10+
- **人物検出**: Ultralytics YOLOv9
- **人物追跡**: BoT-SORT
- **セグメンテーション**: SAM2
- **動画処理**: OpenCV
- **実行環境**: Google Colab / Hugging Face Spaces

## インストール

```bash
pip install -r requirements.txt
```

## 使用方法

### ローカル実行
```bash
python app.py
```

### Hugging Face Spacesデプロイ
1. このリポジトリをHugging Face Spacesに複製
2. 自動的にデプロイが開始されます

## 対応フォーマット
- **入力**: MP4, AVI, MOV形式の動画ファイル
- **出力**: トラッキング結果付きMP4動画

## ライセンス
MIT License

## 著者
AI Developer - Precision Person Tracker Project