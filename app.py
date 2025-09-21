"""
Cloud-Based Precision Person Tracker
メインアプリケーション - Gradio UI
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

from pipeline.video_processor import VideoProcessingPipeline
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
                        progress=gr.Progress()) -> Tuple[Optional[str], str, str]:
    """
    Gradio用の動画処理関数
    
    Args:
        video_file: アップロードされた動画ファイル
        confidence_threshold: YOLO検出信頼度閾値
        max_disappeared: トラッカーの最大消失フレーム数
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
        processing_status["status"] = "初期化中..."
        
        logger.info(f"Starting video processing: {video_file}")
        
        # ファイルの保存と検証
        progress(0.1, desc="ファイルを処理中...")
        processing_status["status"] = "ファイルを検証中..."
        
        input_path, file_id = file_manager.save_uploaded_file(video_file)
        
        # 動画ファイルの妥当性チェック
        is_valid, validation_message = file_manager.validate_video_file(input_path)
        if not is_valid:
            return None, "", f"❌ {validation_message}"
        
        # 出力パスを生成
        output_path = file_manager.get_output_path(file_id, "_tracked")
        
        # パイプラインの設定を更新
        progress(0.2, desc="AI モデルを設定中...")
        processing_status["status"] = "AI モデルを設定中..."
        
        pipeline.detector.confidence_threshold = confidence_threshold
        pipeline.tracker.max_disappeared = max_disappeared
        
        # 進捗コールバック関数
        def progress_callback(current_frame: int, total_frames: int, status: str):
            progress_ratio = 0.2 + (current_frame / total_frames) * 0.7  # 20%から90%まで
            progress(progress_ratio, desc=f"フレーム {current_frame}/{total_frames}")
            processing_status["progress"] = int(progress_ratio * 100)
            processing_status["status"] = status
        
        # 動画処理実行
        logger.info("Starting video processing pipeline...")
        start_time = time.time()
        
        stats = pipeline.process_video(
            input_path=input_path,
            output_path=output_path,
            progress_callback=progress_callback,
            save_intermediate=False  # Gradio版では中間結果は保存しない
        )
        
        processing_time = time.time() - start_time
        
        progress(0.95, desc="処理完了、結果を準備中...")
        processing_status["status"] = "処理完了、結果を準備中..."
        
        # 処理結果メッセージを生成
        result_message = f"""
✅ **動画処理が完了しました！**

**📊 処理統計**
- 総フレーム数: {stats['total_frames']}
- 処理時間: {processing_time:.1f}秒
- 処理速度: {stats['fps']:.1f} FPS
- 検出した人物: {stats['total_detections']} 人
- 追跡したトラック: {stats['total_tracks']} 個
- セグメンテーション: {stats['total_segments']} 個

**⚙️ 処理設定**
- 検出信頼度: {confidence_threshold}
- 追跡設定: 最大消失フレーム数 {max_disappeared}

**💾 ファイル情報**
- 入力ファイル: {os.path.basename(input_path)}
- 出力ファイル: {os.path.basename(output_path)}
"""
        
        progress(1.0, desc="完了！")
        processing_status["status"] = "処理完了"
        
        logger.info(f"Video processing completed successfully in {processing_time:.2f}s")
        
        # 入力ファイルを削除（ストレージ節約）
        file_manager.delete_file(input_path)
        
        return output_path, result_message, ""
        
    except Exception as e:
        error_msg = f"❌ 処理中にエラーが発生しました: {str(e)}"
        logger.error(f"Error in video processing: {e}")
        logger.error(traceback.format_exc())
        return None, "", error_msg
        
    finally:
        processing_status["is_processing"] = False
        processing_status["progress"] = 0
        processing_status["status"] = ""


def get_app_info() -> str:
    """アプリケーション情報を取得"""
    info = f"""
## 🤖 Cloud-Based Precision Person Tracker

### 📋 システム情報
- **AI モデル**: YOLOv9 + BoT-SORT + SAM2
- **処理方式**: 3段階パイプライン（検出→追跡→精密化）
- **対応形式**: MP4, AVI, MOV, MKV, WMV
- **最大ファイルサイズ**: 500MB
- **最大動画長**: 10分

### 🔧 処理パイプライン
1. **YOLOv9**: 高精度人物検出
2. **BoT-SORT**: オクルージョン対応追跡
3. **SAM2**: ピクセルレベル精密セグメンテーション

### 📚 使用方法
1. 動画ファイルをアップロード
2. パラメータを調整（任意）
3. 「🚀 動画を処理する」をクリック
4. 処理完了後、結果動画をダウンロード

### ⚠️ 注意事項
- 処理時間は動画の長さと内容に依存します
- 一時ファイルは24時間後に自動削除されます
- 複数人物の同時追跡に対応しています
"""
    
    # システム状態も追加
    if file_manager:
        usage_info = file_manager.get_temp_dir_usage()
        info += f"""

### 💽 システム状態
- 一時ファイル数: {usage_info['file_count']}
- 使用容量: {usage_info['total_size_mb']:.1f} MB
"""
    
    return info


def create_gradio_interface():
    """Gradio インターフェースを作成"""
    
    # カスタムCSS
    custom_css = """
    .gradio-container {
        max-width: 1200px !important;
        margin: auto;
    }
    .header {
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        color: white;
    }
    .status-box {
        background-color: #f0f9ff;
        border: 1px solid #0ea5e9;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
    }
    .error-box {
        background-color: #fef2f2;
        border: 1px solid #ef4444;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
    }
    """
    
    # メインインターフェース
    with gr.Blocks(css=custom_css, title="Cloud-Based Precision Person Tracker") as app:
        
        # ヘッダー
        gr.HTML("""
        <div class="header">
            <h1>🤖 Cloud-Based Precision Person Tracker</h1>
            <p>クラウド実行型 高精度人物トラッキングアプリ</p>
            <p><strong>YOLOv9 + BoT-SORT + SAM2</strong> による最先端AI技術</p>
        </div>
        """)
        
        with gr.Row():
            # 左側：入力とコントロール
            with gr.Column(scale=2):
                gr.Markdown("### 📹 動画アップロード")
                
                video_input = gr.File(
                    label="動画ファイルを選択 (MP4, AVI, MOV, MKV, WMV)",
                    file_types=["video"],
                    file_count="single"
                )
                
                gr.Markdown("### ⚙️ 処理パラメータ")
                
                with gr.Row():
                    confidence_slider = gr.Slider(
                        minimum=0.1,
                        maximum=0.9,
                        value=0.5,
                        step=0.1,
                        label="検出信頼度閾値",
                        info="人物検出の信頼度閾値。高いと精度向上、低いと検出数増加"
                    )
                
                with gr.Row():
                    max_disappeared_slider = gr.Slider(
                        minimum=10,
                        maximum=100,
                        value=30,
                        step=10,
                        label="最大消失フレーム数",
                        info="人物が見えなくなってからIDを削除するまでのフレーム数"
                    )
                
                # 処理ボタン
                process_btn = gr.Button(
                    "🚀 動画を処理する",
                    variant="primary",
                    size="lg"
                )
                
            # 右側：アプリ情報
            with gr.Column(scale=1):
                app_info = gr.Markdown(get_app_info())
        
        # 結果表示エリア
        gr.Markdown("### 📊 処理結果")
        
        with gr.Row():
            # 処理結果動画
            with gr.Column(scale=2):
                result_video = gr.Video(
                    label="処理済み動画",
                    show_label=True
                )
                
                result_message = gr.Markdown(
                    value="",
                    visible=False
                )
            
            # エラーメッセージ
            with gr.Column(scale=1):
                error_message = gr.Markdown(
                    value="",
                    visible=False
                )
        
        # イベントハンドラー
        process_btn.click(
            fn=process_video_gradio,
            inputs=[
                video_input,
                confidence_slider,
                max_disappeared_slider
            ],
            outputs=[
                result_video,
                result_message,
                error_message
            ],
            show_progress="full"
        )
        
        # 結果表示の更新
        def update_visibility(video_path, message, error):
            """結果表示の可視性を更新"""
            return (
                gr.Markdown(value=message, visible=bool(message)),
                gr.Markdown(value=error, visible=bool(error))
            )
        
        # 出力の可視性を制御
        process_btn.click(
            fn=update_visibility,
            inputs=[result_video, result_message, error_message],
            outputs=[result_message, error_message]
        )
        
        # フッター
        gr.HTML("""
        <div style="text-align: center; margin-top: 30px; padding: 20px; background-color: #f8fafc; border-radius: 10px;">
            <p><strong>🔬 技術仕様</strong></p>
            <p>YOLOv9 (人物検出) → BoT-SORT (追跡) → SAM2 (精密化)</p>
            <p style="color: #666; font-size: 0.9em;">
                © 2025 Cloud-Based Precision Person Tracker | 
                データは24時間後に自動削除されます
            </p>
        </div>
        """)
    
    return app


def main():
    """メイン関数"""
    logger.info("Starting Cloud-Based Precision Person Tracker...")
    
    # アプリケーションの初期化
    if not initialize_app():
        logger.error("Failed to initialize application. Exiting...")
        return
    
    # Gradio インターフェースを作成
    app = create_gradio_interface()
    
    # アプリケーションを起動
    try:
        logger.info("Launching Gradio application...")
        app.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            debug=False,
            show_error=True,
            quiet=False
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