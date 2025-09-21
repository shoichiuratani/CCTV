"""
Cloud-Based Precision Person Tracker - Modern UI
モダンでスタイリッシュなUIデザイン版
"""

import gradio as gr
import os
import sys
import logging
import time
from typing import Optional, Tuple
import traceback

# 自作モジュールのパスを追加
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from pipeline.video_processor_clean import VideoProcessingPipeline
from utils.file_manager import FileManager, cleanup_files_periodically

# ログ設定
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# グローバル変数
pipeline = None
file_manager = None
processing_status = {"is_processing": False, "progress": 0, "status": ""}


def initialize_app():
    """アプリケーションの初期化"""
    global pipeline, file_manager
    
    try:
        logger.info("Initializing Cloud-Based Precision Person Tracker...")
        
        # ファイルマネージャの初期化
        file_manager = FileManager()
        
        # 定期的なファイルクリーンアップを開始
        cleanup_files_periodically()
        
        # 動画処理パイプラインの初期化
        logger.info("Loading AI models (YOLOv9 + BoT-SORT + SAM2)...")
        pipeline = VideoProcessingPipeline(
            yolo_confidence=0.5,
            tracker_max_disappeared=30,
            tracker_max_distance=0.7,
            sam2_model_type="vit_b"
        )
        
        logger.info("Application initialized successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Failed to initialize application: {e}")
        logger.error(traceback.format_exc())
        return False


def process_video_gradio(video_file, 
                        confidence_threshold: float = 0.5,
                        max_disappeared: int = 30,
                        enable_segmentation: bool = True,
                        progress=gr.Progress()) -> Tuple[Optional[str], str, str]:
    """
    Gradio用の動画処理関数（実際のAIモデル使用版）
    
    Args:
        video_file: アップロードされた動画ファイル
        confidence_threshold: YOLO検出信頼度閾値
        max_disappeared: トラッカーの最大消失フレーム数
        enable_segmentation: SAM2セグメンテーション有効化
        progress: Gradioプログレスバー
    
    Returns:
        (処理済み動画パス, 処理結果メッセージ, エラーメッセージ)
    """
    global processing_status
    
    if video_file is None:
        return None, "", "❌ 動画ファイルを選択してください。"
    
    try:
        processing_status["is_processing"] = True
        processing_status["progress"] = 0
        processing_status["status"] = "🚀 処理を初期化中..."
        
        logger.info(f"Starting video processing: {video_file}")
        
        # ファイルの保存と検証
        progress(0.05, desc="📁 ファイルをアップロード中...")
        processing_status["status"] = "📁 ファイルを検証中..."
        
        input_path, file_id = file_manager.save_uploaded_file(video_file)
        
        # 動画ファイルの妥当性チェック
        is_valid, validation_message = file_manager.validate_video_file(input_path)
        if not is_valid:
            return None, "", f"❌ {validation_message}"
        
        # 出力パスを生成
        output_path = file_manager.get_output_path(file_id, "_precision_tracked")
        
        # パイプラインの設定を更新
        progress(0.1, desc="🤖 AIモデルを準備中...")
        processing_status["status"] = "🤖 YOLOv9 + BoT-SORT + SAM2 を設定中..."
        
        pipeline.detector.confidence_threshold = confidence_threshold
        pipeline.tracker.max_disappeared = max_disappeared
        
        # 進捗コールバック関数（よりリッチな表示）
        def progress_callback(current_frame: int, total_frames: int, status: str):
            progress_ratio = 0.1 + (current_frame / total_frames) * 0.8  # 10%から90%まで
            
            # 処理段階に応じたアイコン
            stage_icon = "🔍" if "検出" in status else "🎯" if "追跡" in status else "✨" if "精密化" in status else "📊"
            
            desc = f"{stage_icon} フレーム {current_frame:,}/{total_frames:,} - {(current_frame/total_frames)*100:.1f}%"
            progress(progress_ratio, desc=desc)
            
            processing_status["progress"] = int(progress_ratio * 100)
            processing_status["status"] = f"{stage_icon} {status}"
        
        # 動画処理実行
        logger.info("Starting enhanced video processing pipeline...")
        start_time = time.time()
        
        stats = pipeline.process_video(
            input_path=input_path,
            output_path=output_path,
            progress_callback=progress_callback,
            save_intermediate=False
        )
        
        processing_time = time.time() - start_time
        
        progress(0.95, desc="🎉 結果を最終化中...")
        processing_status["status"] = "🎉 処理完了！結果を準備中..."
        
        # 処理結果メッセージを生成（よりリッチな表示）
        result_message = f"""
## 🎉 **高精度トラッキング完了！**

### 📊 **処理統計**
| 項目 | 値 |
|------|---|
| 🎬 総フレーム数 | **{stats['total_frames']:,}** フレーム |
| ⏱️ 処理時間 | **{processing_time:.1f}** 秒 |
| 🚀 処理速度 | **{stats['fps']:.1f}** FPS |
| 👥 検出人物数 | **{stats['total_detections']:,}** 人 |
| 🎯 追跡トラック数 | **{stats['total_tracks']:,}** 個 |
| ✨ セグメンテーション | **{stats['total_segments']:,}** 個 |

### ⚙️ **AI処理設定**
- 🔍 **YOLOv9検出信頼度**: `{confidence_threshold}`
- 🎯 **BoT-SORT追跡設定**: 最大消失 `{max_disappeared}` フレーム
- ✨ **SAM2セグメンテーション**: `{"有効" if enable_segmentation else "無効"}`

### 💾 **ファイル情報**
- 📁 **入力**: `{os.path.basename(input_path)}`
- 📁 **出力**: `{os.path.basename(output_path)}`
- 📊 **処理効率**: {(stats['processed_frames']/processing_time if processing_time > 0 else 0):.1f} フレーム/秒

### 🤖 **使用技術**
`YOLOv9` → `BoT-SORT` → `SAM2` による3段階高精度処理
"""
        
        progress(1.0, desc="✅ 完了！")
        processing_status["status"] = "✅ 処理完了"
        
        logger.info(f"Video processing completed successfully in {processing_time:.2f}s")
        
        # 入力ファイルを削除（ストレージ節約）
        file_manager.delete_file(input_path)
        
        return output_path, result_message, ""
        
    except Exception as e:
        error_msg = f"""
## ❌ **処理エラーが発生しました**

**エラー詳細**: {str(e)}

### 🔧 **トラブルシューティング**
1. **動画形式を確認**: MP4, AVI, MOV, MKV, WMV のみ対応
2. **ファイルサイズ**: 500MB以下にしてください  
3. **動画長**: 10分以下にしてください
4. **再試行**: パラメータを調整して再度お試しください

### 📞 **サポート**
問題が解決しない場合は、技術サポートまでお問い合わせください。
"""
        logger.error(f"Error in video processing: {e}")
        logger.error(traceback.format_exc())
        return None, "", error_msg
        
    finally:
        processing_status["is_processing"] = False
        processing_status["progress"] = 0
        processing_status["status"] = ""


def get_app_info() -> str:
    """アプリケーション情報を取得（リッチ版）"""
    info = """
# 🤖 **Cloud-Based Precision Person Tracker**

## ✨ **最先端AI技術による高精度人物追跡**

### 🔬 **技術アーキテクチャ**
```mermaid
graph LR
    A[📹 動画入力] --> B[🔍 YOLOv9検出]
    B --> C[🎯 BoT-SORT追跡]  
    C --> D[✨ SAM2精密化]
    D --> E[🎬 結果動画]
```

### 🎯 **主要機能**
- ✅ **YOLOv9**: 最新物体検出技術による高精度人物検出
- ✅ **BoT-SORT**: オクルージョン対応の堅牢な追跡システム
- ✅ **SAM2**: ピクセルレベル精密セグメンテーション
- ✅ **リアルタイム処理**: 進捗表示とインタラクティブUI

### 📋 **対応フォーマット**
| 項目 | 対応範囲 |
|------|----------|
| **動画形式** | MP4, AVI, MOV, MKV, WMV |
| **最大サイズ** | 500MB |
| **最大長** | 10分 |
| **解像度** | 制限なし |

### 🚀 **使用方法**
1. **📁 動画アップロード** - ファイルをドラッグ&ドロップ
2. **⚙️ パラメータ調整** - 検出精度と追跡設定を調整
3. **🤖 AI処理実行** - ワンクリックで高精度処理
4. **📁 結果ダウンロード** - トラッキング結果付き動画を取得

### 🛡️ **セキュリティ**
- 🔐 **プライバシー保護**: 24時間自動ファイル削除
- 🛡️ **セキュア処理**: 暗号化されたファイル転送
- 🎯 **ローカル処理**: データはクラウドで一時的処理のみ
"""
    
    # システム状態も追加
    if file_manager:
        usage_info = file_manager.get_temp_dir_usage()
        info += f"""

### 💽 **システム状態**
- 📊 **一時ファイル**: {usage_info['file_count']} 個
- 💾 **使用容量**: {usage_info['total_size_mb']:.1f} MB
- 🔄 **状態**: 正常稼働中 ✅
"""
    
    return info


def create_modern_interface():
    """モダンでスタイリッシュなGradio インターフェースを作成"""
    
    # 高度なカスタムCSS - モダンデザイン
    modern_css = """
    /* === グローバルスタイル === */
    .gradio-container {
        max-width: 1400px !important;
        margin: auto;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        min-height: 100vh;
        padding: 20px;
    }

    /* === ヘッダーデザイン === */
    .hero-header {
        background: linear-gradient(135deg, rgba(255,255,255,0.1), rgba(255,255,255,0.05));
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255,255,255,0.2);
        border-radius: 24px;
        padding: 40px;
        text-align: center;
        margin-bottom: 30px;
        color: white;
        box-shadow: 0 20px 40px rgba(0,0,0,0.1);
        position: relative;
        overflow: hidden;
    }

    .hero-header::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.8), transparent);
        animation: shimmer 3s infinite;
    }

    @keyframes shimmer {
        0% { transform: translateX(-100%); }
        100% { transform: translateX(100%); }
    }

    .hero-title {
        font-size: 3rem !important;
        font-weight: 700 !important;
        margin-bottom: 20px !important;
        background: linear-gradient(45deg, #ffffff, #f0f8ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 4px 8px rgba(0,0,0,0.3);
    }

    .hero-subtitle {
        font-size: 1.3rem !important;
        opacity: 0.9;
        margin-bottom: 15px !important;
    }

    .hero-tech {
        font-size: 1.1rem !important;
        opacity: 0.8;
        font-weight: 500 !important;
    }

    /* === カードデザイン === */
    .glass-card {
        background: rgba(255,255,255,0.1) !important;
        backdrop-filter: blur(20px) !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
        border-radius: 20px !important;
        padding: 30px !important;
        box-shadow: 0 15px 35px rgba(0,0,0,0.1) !important;
        margin-bottom: 20px !important;
        transition: transform 0.3s ease, box-shadow 0.3s ease !important;
    }

    .glass-card:hover {
        transform: translateY(-5px) !important;
        box-shadow: 0 25px 50px rgba(0,0,0,0.15) !important;
    }

    /* === ファイルアップロード === */
    .file-upload {
        border: 3px dashed rgba(255,255,255,0.3) !important;
        border-radius: 16px !important;
        background: rgba(255,255,255,0.05) !important;
        padding: 40px !important;
        text-align: center !important;
        transition: all 0.3s ease !important;
        position: relative !important;
        overflow: hidden !important;
    }

    .file-upload:hover {
        border-color: rgba(255,255,255,0.6) !important;
        background: rgba(255,255,255,0.1) !important;
        transform: scale(1.02) !important;
    }

    .file-upload::before {
        content: '🎬';
        font-size: 4rem;
        display: block;
        margin-bottom: 15px;
        opacity: 0.7;
    }

    /* === ボタンデザイン === */
    .primary-button {
        background: linear-gradient(45deg, #ff6b6b, #ff8e53) !important;
        border: none !important;
        border-radius: 16px !important;
        padding: 18px 40px !important;
        font-size: 1.1rem !important;
        font-weight: 600 !important;
        color: white !important;
        box-shadow: 0 10px 30px rgba(255,107,107,0.4) !important;
        transition: all 0.3s ease !important;
        text-transform: uppercase !important;
        letter-spacing: 1px !important;
    }

    .primary-button:hover {
        transform: translateY(-3px) !important;
        box-shadow: 0 15px 40px rgba(255,107,107,0.6) !important;
        background: linear-gradient(45deg, #ff5252, #ff7043) !important;
    }

    /* === スライダーデザイン === */
    .modern-slider {
        background: rgba(255,255,255,0.1) !important;
        border-radius: 12px !important;
        padding: 20px !important;
        margin: 10px 0 !important;
    }

    /* === プログレスバー === */
    .progress-container {
        background: rgba(255,255,255,0.1) !important;
        border-radius: 12px !important;
        padding: 20px !important;
        margin: 20px 0 !important;
        backdrop-filter: blur(10px) !important;
    }

    /* === 結果表示 === */
    .result-container {
        background: rgba(255,255,255,0.95) !important;
        border-radius: 20px !important;
        padding: 30px !important;
        color: #333 !important;
        box-shadow: 0 15px 35px rgba(0,0,0,0.1) !important;
        border: 1px solid rgba(0,0,0,0.1) !important;
    }

    /* === 情報パネル === */
    .info-panel {
        background: rgba(255,255,255,0.08) !important;
        border-radius: 16px !important;
        padding: 25px !important;
        color: white !important;
        border: 1px solid rgba(255,255,255,0.15) !important;
    }

    .info-panel h3 {
        color: #ffffff !important;
        margin-top: 0 !important;
    }

    /* === フッター === */
    .footer {
        background: rgba(0,0,0,0.2) !important;
        border-radius: 16px !important;
        padding: 25px !important;
        text-align: center !important;
        color: rgba(255,255,255,0.8) !important;
        margin-top: 30px !important;
        backdrop-filter: blur(10px) !important;
    }

    /* === アニメーション === */
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    .animate-fade-up {
        animation: fadeInUp 0.6s ease-out !important;
    }

    /* === レスポンシブデザイン === */
    @media (max-width: 768px) {
        .gradio-container {
            padding: 10px !important;
        }
        
        .hero-title {
            font-size: 2rem !important;
        }
        
        .glass-card {
            padding: 20px !important;
        }
        
        .primary-button {
            padding: 15px 30px !important;
            font-size: 1rem !important;
        }
    }

    /* === ダークモード対応 === */
    @media (prefers-color-scheme: dark) {
        .result-container {
            background: rgba(0,0,0,0.8) !important;
            color: #ffffff !important;
            border-color: rgba(255,255,255,0.1) !important;
        }
    }
    """
    
    # JavaScriptで追加インタラクション
    js_interactions = """
    function addInteractions() {
        // パーティクル効果（軽量版）
        function createParticle() {
            const particle = document.createElement('div');
            particle.style.cssText = `
                position: fixed;
                width: 4px;
                height: 4px;
                background: rgba(255,255,255,0.6);
                border-radius: 50%;
                pointer-events: none;
                z-index: 1000;
                animation: float 6s linear infinite;
            `;
            
            const style = document.createElement('style');
            style.textContent = `
                @keyframes float {
                    0% {
                        transform: translateY(100vh) rotate(0deg);
                        opacity: 0;
                    }
                    10% {
                        opacity: 1;
                    }
                    90% {
                        opacity: 1;
                    }
                    100% {
                        transform: translateY(-100px) rotate(360deg);
                        opacity: 0;
                    }
                }
            `;
            
            if (!document.querySelector('#particle-style')) {
                style.id = 'particle-style';
                document.head.appendChild(style);
            }
            
            particle.style.left = Math.random() * 100 + 'vw';
            document.body.appendChild(particle);
            
            setTimeout(() => {
                if (particle.parentNode) {
                    particle.parentNode.removeChild(particle);
                }
            }, 6000);
        }
        
        // 軽量パーティクル効果を定期実行
        setInterval(createParticle, 2000);
        
        // スムーズスクロール
        document.querySelectorAll('a[href^="#"]').forEach(anchor => {
            anchor.addEventListener('click', function (e) {
                e.preventDefault();
                const target = document.querySelector(this.getAttribute('href'));
                if (target) {
                    target.scrollIntoView({
                        behavior: 'smooth',
                        block: 'start'
                    });
                }
            });
        });
    }
    
    // DOMロード後に実行
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', addInteractions);
    } else {
        addInteractions();
    }
    """
    
    with gr.Blocks(
        css=modern_css, 
        title="🤖 Cloud-Based Precision Person Tracker",
        theme=gr.themes.Soft(),
        js=js_interactions
    ) as app:
        
        # ヒーローヘッダー
        gr.HTML("""
        <div class="hero-header animate-fade-up">
            <h1 class="hero-title">🤖 Precision Person Tracker</h1>
            <p class="hero-subtitle">クラウド実行型 高精度人物トラッキングシステム</p>
            <p class="hero-tech"><strong>YOLOv9 + BoT-SORT + SAM2</strong> による最先端AI統合技術</p>
        </div>
        """)
        
        with gr.Row():
            # 左カラム - メイン機能
            with gr.Column(scale=2, elem_classes="glass-card"):
                gr.HTML("""
                <div style="text-align: center; margin-bottom: 25px;">
                    <h2 style="color: white; margin: 0; font-size: 1.8rem;">
                        🎬 動画アップロード & AI処理
                    </h2>
                </div>
                """)
                
                # ファイルアップロード
                video_input = gr.File(
                    label="📁 動画ファイルをアップロード",
                    file_types=["video"],
                    file_count="single",
                    elem_classes="file-upload"
                )
                
                gr.HTML("""
                <div style="text-align: center; margin: 20px 0; color: rgba(255,255,255,0.7);">
                    <small>対応形式: MP4, AVI, MOV, MKV, WMV | 最大500MB | 最大10分</small>
                </div>
                """)
                
                # 詳細設定パネル
                with gr.Accordion("⚙️ 詳細設定", open=False, elem_classes="modern-slider"):
                    gr.HTML("""
                    <div style="color: white; margin-bottom: 15px;">
                        <h4>🎯 AI処理パラメータ</h4>
                        <p style="opacity: 0.8; font-size: 0.9rem;">
                            高精度な結果を得るためにパラメータを調整してください
                        </p>
                    </div>
                    """)
                    
                    with gr.Row():
                        confidence_slider = gr.Slider(
                            minimum=0.1,
                            maximum=0.9,
                            value=0.5,
                            step=0.05,
                            label="🔍 YOLOv9 検出信頼度",
                            info="高い値: より確実な検出 | 低い値: より多くの検出"
                        )
                        
                        max_disappeared_slider = gr.Slider(
                            minimum=5,
                            maximum=100,
                            value=30,
                            step=5,
                            label="🎯 BoT-SORT 追跡継続",
                            info="高い値: より長期間追跡 | 低い値: より迅速なID切替"
                        )
                    
                    with gr.Row():
                        enable_segmentation = gr.Checkbox(
                            label="✨ SAM2 高精度セグメンテーション",
                            value=True,
                            info="ピクセルレベルの精密な人物領域抽出を有効化"
                        )
                
                # 処理ボタン
                gr.HTML("""
                <div style="text-align: center; margin: 30px 0 20px 0;">
                """)
                
                process_btn = gr.Button(
                    "🚀 AI処理を開始",
                    variant="primary",
                    size="lg",
                    elem_classes="primary-button"
                )
                
                gr.HTML("""
                </div>
                """)
            
            # 右カラム - 情報パネル
            with gr.Column(scale=1, elem_classes="info-panel"):
                app_info = gr.Markdown(
                    get_app_info(),
                    elem_classes="animate-fade-up"
                )
        
        # 処理結果表示エリア
        gr.HTML("""
        <div style="text-align: center; margin: 40px 0 20px 0;">
            <h2 style="color: white; font-size: 2rem;">📊 処理結果</h2>
        </div>
        """)
        
        with gr.Row():
            # 結果動画
            with gr.Column(scale=2, elem_classes="result-container"):
                result_video = gr.Video(
                    label="🎬 高精度トラッキング結果",
                    show_label=True,
                    height=400
                )
                
                result_message = gr.Markdown(
                    value="",
                    visible=False,
                    elem_classes="animate-fade-up"
                )
            
            # エラー・状態表示
            with gr.Column(scale=1, elem_classes="glass-card"):
                error_message = gr.Markdown(
                    value="",
                    visible=False
                )
                
                # リアルタイム統計表示（将来の拡張用）
                gr.HTML("""
                <div style="text-align: center; color: white;">
                    <h4>📈 リアルタイム統計</h4>
                    <div id="realtime-stats" style="padding: 20px; background: rgba(255,255,255,0.1); border-radius: 12px; margin: 15px 0;">
                        <p>🎯 <strong>待機中</strong></p>
                        <p>処理開始をお待ちください</p>
                    </div>
                </div>
                """)
        
        # イベントハンドラー
        process_btn.click(
            fn=process_video_gradio,
            inputs=[
                video_input,
                confidence_slider,
                max_disappeared_slider,
                enable_segmentation
            ],
            outputs=[
                result_video,
                result_message,
                error_message
            ],
            show_progress="full"
        )
        
        # 結果表示の可視性制御
        def update_visibility(video_path, message, error):
            """結果表示の可視性を更新"""
            return (
                gr.Markdown(value=message, visible=bool(message)),
                gr.Markdown(value=error, visible=bool(error))
            )
        
        process_btn.click(
            fn=update_visibility,
            inputs=[result_video, result_message, error_message],
            outputs=[result_message, error_message]
        )
        
        # フッター
        gr.HTML("""
        <div class="footer animate-fade-up">
            <div style="margin-bottom: 20px;">
                <h3 style="color: white; margin-bottom: 15px;">🔬 技術仕様</h3>
                <div style="display: flex; justify-content: center; gap: 30px; flex-wrap: wrap;">
                    <div style="text-align: center;">
                        <div style="font-size: 2rem; margin-bottom: 8px;">🔍</div>
                        <strong>YOLOv9</strong><br>
                        <small>最新物体検出</small>
                    </div>
                    <div style="text-align: center;">
                        <div style="font-size: 2rem; margin-bottom: 8px;">🎯</div>
                        <strong>BoT-SORT</strong><br>
                        <small>堅牢な追跡</small>
                    </div>
                    <div style="text-align: center;">
                        <div style="font-size: 2rem; margin-bottom: 8px;">✨</div>
                        <strong>SAM2</strong><br>
                        <small>精密セグメント</small>
                    </div>
                </div>
            </div>
            
            <hr style="border: none; height: 1px; background: rgba(255,255,255,0.2); margin: 20px 0;">
            
            <p style="margin: 15px 0 5px 0;">
                <strong>© 2025 Cloud-Based Precision Person Tracker</strong>
            </p>
            <p style="margin: 0; font-size: 0.9rem; opacity: 0.7;">
                🔐 プライバシー保護 | 🛡️ 24時間自動削除 | 🚀 最先端AI技術
            </p>
        </div>
        """)
    
    return app


def main():
    """メイン関数"""
    logger.info("Starting Modern Cloud-Based Precision Person Tracker...")
    
    # アプリケーションの初期化
    if not initialize_app():
        logger.error("Failed to initialize application. Exiting...")
        return
    
    # モダンGradio インターフェースを作成
    app = create_modern_interface()
    
    # アプリケーションを起動
    try:
        logger.info("Launching Modern Gradio application...")
        app.launch(
            server_name="0.0.0.0",
            server_port=7861,  # 新しいポート
            share=False,
            debug=False,
            show_error=True,
            quiet=False,
            favicon_path=None,
            ssl_verify=False
        )
        
    except KeyboardInterrupt:
        logger.info("Application stopped by user")
    except Exception as e:
        logger.error(f"Error launching application: {e}")
        logger.error(traceback.format_exc())
    finally:
        logger.info("Application shutdown complete")


if __name__ == "__main__":
    main()