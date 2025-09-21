"""
テスト用簡易アプリケーション
依存関係の問題を回避してコア機能をテスト
"""

import gradio as gr
import cv2
import numpy as np
import os
import logging
from pathlib import Path
import tempfile
import time

# ログ設定
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SimplePersonTracker:
    """シンプルな人物追跡のデモ実装"""
    
    def __init__(self):
        self.colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
            (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 0, 255)
        ]
    
    def process_video_demo(self, video_path: str, output_path: str) -> dict:
        """
        デモ用の動画処理（実際のAIモデルの代わりに簡易実装）
        """
        try:
            # 動画を開く
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")
            
            # 動画情報を取得
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # 出力動画の設定
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            frame_count = 0
            dummy_tracks = []
            
            # ダミートラック（デモ用）
            for i in range(3):  # 3つのダミー人物
                track = {
                    'id': i + 1,
                    'x': 100 + i * 200,
                    'y': 100 + i * 50,
                    'w': 80,
                    'h': 160,
                    'vx': np.random.choice([-2, -1, 0, 1, 2]),
                    'vy': np.random.choice([-1, 0, 1])
                }
                dummy_tracks.append(track)
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # ダミートラッキング処理
                for track in dummy_tracks:
                    # 位置を更新
                    track['x'] += track['vx']
                    track['y'] += track['vy']
                    
                    # 境界チェック
                    if track['x'] < 0 or track['x'] + track['w'] > width:
                        track['vx'] *= -1
                    if track['y'] < 0 or track['y'] + track['h'] > height:
                        track['vy'] *= -1
                    
                    # 境界内に調整
                    track['x'] = max(0, min(track['x'], width - track['w']))
                    track['y'] = max(0, min(track['y'], height - track['h']))
                    
                    # 描画
                    color = self.colors[(track['id'] - 1) % len(self.colors)]
                    
                    # バウンディングボックス
                    cv2.rectangle(frame, 
                                (track['x'], track['y']), 
                                (track['x'] + track['w'], track['y'] + track['h']), 
                                color, 2)
                    
                    # セグメンテーションマスクのシミュレーション（楕円）
                    center_x = track['x'] + track['w'] // 2
                    center_y = track['y'] + track['h'] // 2
                    
                    # 半透明マスクを作成
                    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                    cv2.ellipse(mask, 
                               (center_x, center_y), 
                               (track['w'] // 3, track['h'] // 2), 
                               0, 0, 360, 255, -1)
                    
                    # マスクをオーバーレイ
                    overlay = frame.copy()
                    overlay[mask > 0] = color
                    cv2.addWeighted(frame, 0.7, overlay, 0.3, 0, frame)
                    
                    # IDラベル
                    label = f"ID:{track['id']}"
                    cv2.putText(frame, label, 
                               (track['x'], track['y'] - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                # フレーム情報を描画
                info_text = f"Frame: {frame_count + 1}/{total_frames} | Demo Mode"
                cv2.putText(frame, info_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, info_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
                
                # フレームを書き込み
                out.write(frame)
                frame_count += 1
            
            # リソースを解放
            cap.release()
            out.release()
            
            return {
                'total_frames': total_frames,
                'processed_frames': frame_count,
                'fps': fps,
                'resolution': f"{width}x{height}",
                'tracks': len(dummy_tracks)
            }
            
        except Exception as e:
            logger.error(f"Error in demo processing: {e}")
            raise


def process_video_demo(video_file, progress=gr.Progress()):
    """Gradio用のデモ処理関数"""
    if video_file is None:
        return None, "", "❌ 動画ファイルを選択してください。"
    
    try:
        progress(0.1, desc="ファイルを準備中...")
        
        # 一時ファイル名を生成
        temp_dir = "temp_files"
        os.makedirs(temp_dir, exist_ok=True)
        
        input_path = video_file
        output_path = os.path.join(temp_dir, f"demo_output_{int(time.time())}.mp4")
        
        # デモ用トラッカーを初期化
        tracker = SimplePersonTracker()
        
        progress(0.3, desc="動画を処理中...")
        
        # デモ処理を実行
        stats = tracker.process_video_demo(input_path, output_path)
        
        progress(0.9, desc="結果を準備中...")
        
        # 結果メッセージを生成
        result_message = f"""
✅ **デモ処理が完了しました！**

📊 **処理統計**
- 総フレーム数: {stats['total_frames']}
- 処理フレーム数: {stats['processed_frames']}
- FPS: {stats['fps']}
- 解像度: {stats['resolution']}
- デモトラック数: {stats['tracks']}

⚠️ **注意**: これはデモモードです。実際のAIモデル（YOLOv9 + BoT-SORT + SAM2）の代わりに、
シンプルなトラッキングシミュレーションを使用しています。

🔧 **実装済み機能**:
- ダミー人物検出・追跡
- セグメンテーションマスクシミュレーション  
- ID付与とオーバーレイ描画
- 動画処理パイプライン
"""
        
        progress(1.0, desc="完了！")
        
        return output_path, result_message, ""
        
    except Exception as e:
        error_msg = f"❌ デモ処理中にエラーが発生しました: {str(e)}"
        logger.error(f"Demo processing error: {e}")
        return None, "", error_msg


def create_demo_interface():
    """デモ用Gradioインターフェース"""
    
    custom_css = """
    .gradio-container { max-width: 1200px !important; margin: auto; }
    .header { 
        text-align: center; 
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); 
        padding: 20px; 
        border-radius: 10px; 
        margin-bottom: 20px; 
        color: white; 
    }
    """
    
    with gr.Blocks(css=custom_css, title="Person Tracker Demo") as demo:
        
        # ヘッダー
        gr.HTML("""
        <div class="header">
            <h1>🤖 Person Tracker Demo</h1>
            <p>クラウド実行型 高精度人物トラッキングアプリ - デモ版</p>
            <p><strong>⚠️ デモモード</strong>: 簡易シミュレーションを使用</p>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📹 動画アップロード")
                
                video_input = gr.File(
                    label="動画ファイル (MP4, AVI, MOV等)",
                    file_types=["video"]
                )
                
                process_btn = gr.Button(
                    "🚀 デモ処理を開始", 
                    variant="primary", 
                    size="lg"
                )
                
                gr.Markdown("""
                ### 📋 デモ機能
                - ✅ 動画ファイル読み込み
                - ✅ ダミー人物トラッキング
                - ✅ セグメンテーション描画
                - ✅ ID管理とオーバーレイ
                - ✅ 結果動画出力
                
                ### ⚠️ 制限事項
                - 実際のAIモデル未使用
                - ダミートラッキングのみ
                - 固定パラメータ
                """)
            
            with gr.Column(scale=2):
                result_video = gr.Video(label="処理結果")
                result_message = gr.Markdown("")
                error_message = gr.Markdown("")
        
        # イベント処理
        process_btn.click(
            fn=process_video_demo,
            inputs=[video_input],
            outputs=[result_video, result_message, error_message],
            show_progress="full"
        )
        
        gr.HTML("""
        <div style="text-align: center; margin-top: 20px; padding: 15px; background-color: #f8fafc; border-radius: 8px;">
            <p><strong>🔬 本格版では以下の技術を使用:</strong></p>
            <p>YOLOv9 (人物検出) → BoT-SORT (追跡) → SAM2 (精密化)</p>
        </div>
        """)
    
    return demo


def main():
    """メイン関数"""
    logger.info("Starting Person Tracker Demo...")
    
    try:
        demo = create_demo_interface()
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False
        )
    except Exception as e:
        logger.error(f"Error launching demo: {e}")


if __name__ == "__main__":
    main()