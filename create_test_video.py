"""
テスト用の動画ファイルを作成
"""

import cv2
import numpy as np
import os
import math


def create_test_video():
    """テスト用の動画を作成（移動する人物をシミュレート）"""
    
    # 動画設定
    width = 640
    height = 480
    fps = 20
    duration = 5  # 秒
    total_frames = fps * duration
    
    # 出力パス
    output_path = "temp_files/test_video.mp4"
    os.makedirs("temp_files", exist_ok=True)
    
    # 動画ライター初期化
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # 複数の移動する「人物」を定義
    persons = [
        {
            'id': 1,
            'start_x': 50,
            'start_y': 200,
            'speed_x': 3,
            'speed_y': 0.5,
            'color': (0, 255, 0),  # 緑
            'size': (40, 80)
        },
        {
            'id': 2,
            'start_x': 300,
            'start_y': 150,
            'speed_x': -2,
            'speed_y': 1,
            'color': (255, 0, 0),  # 青
            'size': (35, 75)
        },
        {
            'id': 3,
            'start_x': 500,
            'start_y': 250,
            'speed_x': -2.5,
            'speed_y': -0.8,
            'color': (0, 0, 255),  # 赤
            'size': (45, 85)
        }
    ]
    
    print(f"Creating test video: {output_path}")
    print(f"Settings: {width}x{height}, {fps} FPS, {duration}s ({total_frames} frames)")
    
    for frame_idx in range(total_frames):
        # 背景を作成（グラデーション）
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 背景グラデーション
        for y in range(height):
            color_val = int(50 + (y / height) * 100)
            frame[y, :] = (color_val, color_val, color_val)
        
        # 各人物を描画
        for person in persons:
            # 現在位置を計算
            x = person['start_x'] + person['speed_x'] * frame_idx
            y = person['start_y'] + person['speed_y'] * frame_idx
            
            # 境界で反射
            if x < 0 or x + person['size'][0] > width:
                person['speed_x'] *= -1
            if y < 0 or y + person['size'][1] > height:
                person['speed_y'] *= -1
            
            # 境界内に調整
            x = max(0, min(x, width - person['size'][0]))
            y = max(0, min(y, height - person['size'][1]))
            
            # 人物を矩形として描画
            w, h = person['size']
            color = person['color']
            
            # 本体（矩形）
            cv2.rectangle(frame, 
                         (int(x), int(y)), 
                         (int(x + w), int(y + h)), 
                         color, -1)
            
            # 頭部（円）
            head_radius = w // 4
            head_center = (int(x + w/2), int(y + head_radius))
            cv2.circle(frame, head_center, head_radius, color, -1)
            
            # IDラベル
            cv2.putText(frame, f"P{person['id']}", 
                       (int(x), int(y - 10)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # フレーム情報
        info_text = f"Test Video - Frame {frame_idx + 1}/{total_frames}"
        cv2.putText(frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        
        # 時間表示
        time_text = f"Time: {frame_idx / fps:.1f}s"
        cv2.putText(frame, time_text, (10, 55), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # フレームを書き込み
        out.write(frame)
    
    # リソースを解放
    out.release()
    
    print(f"Test video created successfully: {output_path}")
    return output_path


if __name__ == "__main__":
    create_test_video()