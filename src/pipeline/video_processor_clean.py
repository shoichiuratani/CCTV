"""
統合動画処理パイプライン（修正版）
YOLOv9 → BoT-SORT → SAM2 の3段階処理を統合
"""

import cv2
import numpy as np
import os
import logging
from typing import Dict, List, Tuple, Optional, Callable
import time
from pathlib import Path
import json
from tqdm import tqdm

# 自作モジュールのインポート
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from models.yolo_detector import YOLOv9PersonDetector
from models.botsort_tracker import BoTSORTTracker
from models.sam2_segmenter import SAM2Segmenter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoProcessingPipeline:
    """統合動画処理パイプライン"""
    
    def __init__(self, 
                 yolo_confidence: float = 0.5,
                 tracker_max_disappeared: int = 30,
                 tracker_max_distance: float = 0.7,
                 sam2_model_type: str = "vit_b",
                 output_fps: Optional[int] = None):
        """
        動画処理パイプラインの初期化
        """
        self.yolo_confidence = yolo_confidence
        self.output_fps = output_fps
        
        logger.info("Initializing video processing pipeline...")
        
        try:
            # 各モジュールの初期化
            logger.info("Loading YOLOv9 detector...")
            self.detector = YOLOv9PersonDetector(confidence_threshold=yolo_confidence)
            
            logger.info("Loading BoT-SORT tracker...")
            self.tracker = BoTSORTTracker(
                max_disappeared=tracker_max_disappeared,
                max_distance=tracker_max_distance
            )
            
            logger.info("Loading SAM2 segmenter...")
            self.segmenter = SAM2Segmenter(model_type=sam2_model_type)
            
            logger.info("Pipeline initialization completed successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize pipeline: {e}")
            raise
        
        # 処理統計
        self.stats = {
            'total_frames': 0,
            'processed_frames': 0,
            'total_detections': 0,
            'total_tracks': 0,
            'total_segments': 0,
            'processing_time': 0.0,
            'fps': 0.0
        }
    
    def process_video(self, 
                     input_path: str, 
                     output_path: str,
                     progress_callback: Optional[Callable[[int, int, str], None]] = None,
                     save_intermediate: bool = False) -> Dict:
        """
        動画を処理してトラッキング結果付き動画を生成
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input video not found: {input_path}")
        
        logger.info(f"Starting video processing: {input_path} -> {output_path}")
        start_time = time.time()
        
        # 出力ディレクトリを作成
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 中間結果保存ディレクトリ
        if save_intermediate:
            intermediate_dir = output_path.replace('.mp4', '_intermediate')
            os.makedirs(intermediate_dir, exist_ok=True)
        
        try:
            # 動画読み込み初期化
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                raise ValueError(f"Cannot open video file: {input_path}")
            
            # 動画情報を取得
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            original_fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            self.stats['total_frames'] = total_frames
            output_fps = self.output_fps or original_fps
            
            logger.info(f"Video info: {width}x{height}, {total_frames} frames, {original_fps} fps")
            
            # 動画書き出し初期化
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, output_fps, (width, height))
            
            if not out.isOpened():
                raise ValueError(f"Cannot create output video: {output_path}")
            
            # フレーム処理ループ
            frame_idx = 0
            all_results = []
            
            with tqdm(total=total_frames, desc="Processing frames") as pbar:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # 進捗コールバック
                    if progress_callback:
                        status = f"Processing frame {frame_idx + 1}/{total_frames}"
                        progress_callback(frame_idx + 1, total_frames, status)
                    
                    # 3段階パイプライン処理
                    frame_result = self._process_single_frame(frame, frame_idx)
                    
                    # 結果をオーバーレイして描画
                    output_frame = self._draw_results(frame, frame_result)
                    
                    # 動画に書き込み
                    out.write(output_frame)
                    
                    # 中間結果を保存
                    if save_intermediate:
                        self._save_intermediate_results(
                            intermediate_dir, frame_idx, frame, frame_result
                        )
                    
                    # 統計更新
                    self.stats['processed_frames'] += 1
                    self.stats['total_detections'] += len(frame_result.get('detections', []))
                    self.stats['total_tracks'] += len(frame_result.get('tracks', []))
                    self.stats['total_segments'] += len(frame_result.get('segments', []))
                    
                    all_results.append(frame_result)
                    frame_idx += 1
                    pbar.update(1)
            
            # リソースを解放
            cap.release()
            out.release()
            cv2.destroyAllWindows()
            
            # 処理統計を計算
            processing_time = time.time() - start_time
            self.stats['processing_time'] = processing_time
            self.stats['fps'] = total_frames / processing_time if processing_time > 0 else 0
            
            logger.info(f"Video processing completed in {processing_time:.2f}s")
            logger.info(f"Average processing speed: {self.stats['fps']:.2f} fps")
            
            # 結果をJSONとして保存
            if save_intermediate:
                results_path = os.path.join(intermediate_dir, "processing_results.json")
                self._save_results_json(results_path, all_results)
            
            return self.stats.copy()
            
        except Exception as e:
            logger.error(f"Error in video processing: {e}")
            raise
        
        finally:
            if 'cap' in locals():
                cap.release()
            if 'out' in locals():
                out.release()
            cv2.destroyAllWindows()
    
    def _process_single_frame(self, frame: np.ndarray, frame_idx: int) -> Dict:
        """単一フレームの3段階処理"""
        frame_result = {
            'frame_idx': frame_idx,
            'detections': [],
            'tracks': [],
            'segments': []
        }
        
        try:
            # ステージ1: YOLOv9による人物検出
            detections = self.detector.detect_persons(frame)
            frame_result['detections'] = detections
            
            if detections:
                # ステージ2: BoT-SORTによるトラッキング
                tracks = self.tracker.update(detections)
                frame_result['tracks'] = tracks
                
                if tracks:
                    # ステージ3: SAM2によるセグメンテーション
                    segments = self.segmenter.segment_persons(frame, tracks)
                    frame_result['segments'] = segments
            
        except Exception as e:
            logger.error(f"Error processing frame {frame_idx}: {e}")
        
        return frame_result
    
    def _draw_results(self, frame: np.ndarray, frame_result: Dict) -> np.ndarray:
        """処理結果をフレームに描画"""
        output_frame = frame.copy()
        
        # セグメンテーション結果を描画（最優先）
        segments = frame_result.get('segments', [])
        if segments:
            output_frame = self.segmenter.visualize_segmentation(output_frame, segments)
        else:
            # セグメンテーションがない場合はトラッキング結果を描画
            tracks = frame_result.get('tracks', [])
            if tracks:
                output_frame = self._draw_tracks(output_frame, tracks)
            else:
                # トラッキングもない場合は検出結果のみ描画
                detections = frame_result.get('detections', [])
                if detections:
                    output_frame = self.detector.visualize_detections(output_frame, detections)
        
        # フレーム情報を描画
        frame_idx = frame_result['frame_idx']
        info_text = f"Frame: {frame_idx + 1} | Tracks: {len(segments)} | Detection: {len(frame_result.get('detections', []))}"
        cv2.putText(output_frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(output_frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
        
        return output_frame
    
    def _draw_tracks(self, frame: np.ndarray, tracks: List[Dict]) -> np.ndarray:
        """トラッキング結果のみを描画"""
        output_frame = frame.copy()
        
        # 色パレット
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
            (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 0, 255)
        ]
        
        for track in tracks:
            track_id = track['track_id']
            bbox = track['bbox']
            confidence = track['confidence']
            
            # 色を選択
            color = colors[(track_id - 1) % len(colors)]
            
            # バウンディングボックスを描画
            x1, y1, x2, y2 = bbox
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), color, 2)
            
            # IDラベルを描画
            label = f"ID:{track_id} ({confidence:.2f})"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(output_frame, (x1, y1 - label_size[1] - 10),
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(output_frame, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return output_frame
    
    def _save_intermediate_results(self, output_dir: str, frame_idx: int, 
                                  frame: np.ndarray, frame_result: Dict):
        """中間結果を保存"""
        try:
            # 処理済みフレームを保存
            output_frame = self._draw_results(frame, frame_result)
            frame_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
            cv2.imwrite(frame_path, output_frame)
            
            # セグメンテーションマスクを保存
            segments = frame_result.get('segments', [])
            if segments:
                mask_dir = os.path.join(output_dir, "masks")
                os.makedirs(mask_dir, exist_ok=True)
                self.segmenter.save_masks(segments, mask_dir, frame_idx)
            
        except Exception as e:
            logger.error(f"Error saving intermediate results for frame {frame_idx}: {e}")
    
    def _save_results_json(self, output_path: str, all_results: List[Dict]):
        """処理結果をJSONファイルとして保存"""
        try:
            # NumPy配列を通常のリストに変換
            serializable_results = []
            for frame_result in all_results:
                serializable_frame = {
                    'frame_idx': frame_result['frame_idx'],
                    'detections': [],
                    'tracks': [],
                    'segments': []
                }
                
                # 検出結果
                for det in frame_result.get('detections', []):
                    serializable_frame['detections'].append({
                        'bbox': det['bbox'],
                        'confidence': float(det['confidence']),
                        'class_id': int(det['class_id'])
                    })
                
                # トラック結果
                for track in frame_result.get('tracks', []):
                    serializable_frame['tracks'].append({
                        'track_id': int(track['track_id']),
                        'bbox': track['bbox'],
                        'confidence': float(track['confidence'])
                    })
                
                # セグメンテーション結果
                for seg in frame_result.get('segments', []):
                    serializable_frame['segments'].append({
                        'track_id': int(seg['track_id']),
                        'bbox': seg['bbox'],
                        'confidence': float(seg['confidence']),
                        'area': int(seg['area'])
                    })
                
                serializable_results.append(serializable_frame)
            
            # 統計情報を含めて保存
            output_data = {
                'stats': self.stats,
                'results': serializable_results
            }
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Results saved to: {output_path}")
            
        except Exception as e:
            logger.error(f"Error saving results JSON: {e}")
    
    def get_stats(self) -> Dict:
        """処理統計を取得"""
        return self.stats.copy()


def test_video_pipeline():
    """動画処理パイプラインのテスト関数"""
    try:
        # テスト用のダミー動画を作成
        output_dir = "/home/user/webapp/temp_files"
        os.makedirs(output_dir, exist_ok=True)
        
        test_video_path = os.path.join(output_dir, "test_input.mp4")
        test_output_path = os.path.join(output_dir, "test_output.mp4")
        
        # ダミー動画作成
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(test_video_path, fourcc, 10.0, (640, 480))
        
        for i in range(30):  # 3秒の動画
            frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            # 移動する矩形を描画（テスト用人物）
            x = 100 + i * 5
            y = 100 + i * 2
            cv2.rectangle(frame, (x, y), (x + 80, y + 160), (0, 255, 0), -1)
            out.write(frame)
        
        out.release()
        
        # パイプラインをテスト
        pipeline = VideoProcessingPipeline()
        
        def progress_callback(current, total, status):
            print(f"Progress: {current}/{total} - {status}")
        
        stats = pipeline.process_video(
            test_video_path, 
            test_output_path, 
            progress_callback=progress_callback,
            save_intermediate=True
        )
        
        print("Pipeline test completed successfully!")
        print(f"Processing stats: {stats}")
        
        return True
        
    except Exception as e:
        logger.error(f"Pipeline test failed: {e}")
        return False


if __name__ == "__main__":
    test_video_pipeline()