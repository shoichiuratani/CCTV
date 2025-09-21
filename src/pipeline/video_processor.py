"""
統合動画処理パイプライン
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
        
        Args:
            yolo_confidence: YOLO検出信頼度閾値
            tracker_max_disappeared: トラッカーの最大消失フレーム数
            tracker_max_distance: トラッカーの最大特徴距離
            sam2_model_type: SAM2モデルタイプ
            output_fps: 出力動画のFPS（Noneの場合は入力と同じ）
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
        
        Args:
            input_path: 入力動画ファイルのパス
            output_path: 出力動画ファイルのパス
            progress_callback: 進捗コールバック関数 (current_frame, total_frames, status)
            save_intermediate: 中間結果を保存するかどうか
        
        Returns:
            処理結果の統計情報
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input video not found: {input_path}")
        
        logger.info(f"Starting video processing: {input_path} -> {output_path}")
        start_time = time.time()
        
        # 出力ディレクトリを作成
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 中間結果保存ディレクトリ
        if save_intermediate:
            intermediate_dir = output_path.replace('.mp4', '_intermediate')\n            os.makedirs(intermediate_dir, exist_ok=True)\n        \n        try:\n            # 動画読み込み初期化\n            cap = cv2.VideoCapture(input_path)\n            if not cap.isOpened():\n                raise ValueError(f"Cannot open video file: {input_path}")\n            \n            # 動画情報を取得\n            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))\n            original_fps = int(cap.get(cv2.CAP_PROP_FPS))\n            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))\n            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))\n            \n            self.stats['total_frames'] = total_frames\n            output_fps = self.output_fps or original_fps\n            \n            logger.info(f"Video info: {width}x{height}, {total_frames} frames, {original_fps} fps")\n            \n            # 動画書き出し初期化\n            fourcc = cv2.VideoWriter_fourcc(*'mp4v')\n            out = cv2.VideoWriter(output_path, fourcc, output_fps, (width, height))\n            \n            if not out.isOpened():\n                raise ValueError(f"Cannot create output video: {output_path}")\n            \n            # フレーム処理ループ\n            frame_idx = 0\n            all_results = []\n            \n            with tqdm(total=total_frames, desc="Processing frames") as pbar:\n                while True:\n                    ret, frame = cap.read()\n                    if not ret:\n                        break\n                    \n                    # 進捗コールバック\n                    if progress_callback:\n                        status = f"Processing frame {frame_idx + 1}/{total_frames}"\n                        progress_callback(frame_idx + 1, total_frames, status)\n                    \n                    # 3段階パイプライン処理\n                    frame_result = self._process_single_frame(frame, frame_idx)\n                    \n                    # 結果をオーバーレイして描画\n                    output_frame = self._draw_results(frame, frame_result)\n                    \n                    # 動画に書き込み\n                    out.write(output_frame)\n                    \n                    # 中間結果を保存\n                    if save_intermediate:\n                        self._save_intermediate_results(\n                            intermediate_dir, frame_idx, frame, frame_result\n                        )\n                    \n                    # 統計更新\n                    self.stats['processed_frames'] += 1\n                    self.stats['total_detections'] += len(frame_result.get('detections', []))\n                    self.stats['total_tracks'] += len(frame_result.get('tracks', []))\n                    self.stats['total_segments'] += len(frame_result.get('segments', []))\n                    \n                    all_results.append(frame_result)\n                    frame_idx += 1\n                    pbar.update(1)\n            \n            # リソースを解放\n            cap.release()\n            out.release()\n            cv2.destroyAllWindows()\n            \n            # 処理統計を計算\n            processing_time = time.time() - start_time\n            self.stats['processing_time'] = processing_time\n            self.stats['fps'] = total_frames / processing_time if processing_time > 0 else 0\n            \n            logger.info(f"Video processing completed in {processing_time:.2f}s")\n            logger.info(f"Average processing speed: {self.stats['fps']:.2f} fps")\n            \n            # 結果をJSONとして保存\n            if save_intermediate:\n                results_path = os.path.join(intermediate_dir, "processing_results.json")\n                self._save_results_json(results_path, all_results)\n            \n            return self.stats.copy()\n            \n        except Exception as e:\n            logger.error(f"Error in video processing: {e}")\n            raise\n        \n        finally:\n            if 'cap' in locals():\n                cap.release()\n            if 'out' in locals():\n                out.release()\n            cv2.destroyAllWindows()\n    \n    def _process_single_frame(self, frame: np.ndarray, frame_idx: int) -> Dict:\n        """\n        単一フレームの3段階処理\n        \n        Args:\n            frame: 入力フレーム\n            frame_idx: フレームインデックス\n        \n        Returns:\n            フレーム処理結果\n        """\n        frame_result = {\n            'frame_idx': frame_idx,\n            'detections': [],\n            'tracks': [],\n            'segments': []\n        }\n        \n        try:\n            # ステージ1: YOLOv9による人物検出\n            detections = self.detector.detect_persons(frame)\n            frame_result['detections'] = detections\n            \n            if detections:\n                # ステージ2: BoT-SORTによるトラッキング\n                tracks = self.tracker.update(detections)\n                frame_result['tracks'] = tracks\n                \n                if tracks:\n                    # ステージ3: SAM2によるセグメンテーション\n                    segments = self.segmenter.segment_persons(frame, tracks)\n                    frame_result['segments'] = segments\n            \n        except Exception as e:\n            logger.error(f"Error processing frame {frame_idx}: {e}")\n        \n        return frame_result\n    \n    def _draw_results(self, frame: np.ndarray, frame_result: Dict) -> np.ndarray:\n        """\n        処理結果をフレームに描画\n        \n        Args:\n            frame: 元フレーム\n            frame_result: 処理結果\n        \n        Returns:\n            描画済みフレーム\n        """\n        output_frame = frame.copy()\n        \n        # セグメンテーション結果を描画（最優先）\n        segments = frame_result.get('segments', [])\n        if segments:\n            output_frame = self.segmenter.visualize_segmentation(output_frame, segments)\n        else:\n            # セグメンテーションがない場合はトラッキング結果を描画\n            tracks = frame_result.get('tracks', [])\n            if tracks:\n                output_frame = self._draw_tracks(output_frame, tracks)\n            else:\n                # トラッキングもない場合は検出結果のみ描画\n                detections = frame_result.get('detections', [])\n                if detections:\n                    output_frame = self.detector.visualize_detections(output_frame, detections)\n        \n        # フレーム情報を描画\n        frame_idx = frame_result['frame_idx']\n        info_text = f"Frame: {frame_idx + 1} | Tracks: {len(segments)} | Detection: {len(frame_result.get('detections', []))}"\n        cv2.putText(output_frame, info_text, (10, 30), \n                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)\n        cv2.putText(output_frame, info_text, (10, 30), \n                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)\n        \n        return output_frame\n    \n    def _draw_tracks(self, frame: np.ndarray, tracks: List[Dict]) -> np.ndarray:\n        """\n        トラッキング結果のみを描画\n        \n        Args:\n            frame: 入力フレーム\n            tracks: トラック結果\n        \n        Returns:\n            描画済みフレーム\n        """\n        output_frame = frame.copy()\n        \n        # 色パレット\n        colors = [\n            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),\n            (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 0, 255)\n        ]\n        \n        for track in tracks:\n            track_id = track['track_id']\n            bbox = track['bbox']\n            confidence = track['confidence']\n            \n            # 色を選択\n            color = colors[(track_id - 1) % len(colors)]\n            \n            # バウンディングボックスを描画\n            x1, y1, x2, y2 = bbox\n            cv2.rectangle(output_frame, (x1, y1), (x2, y2), color, 2)\n            \n            # IDラベルを描画\n            label = f"ID:{track_id} ({confidence:.2f})"\n            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]\n            cv2.rectangle(output_frame, (x1, y1 - label_size[1] - 10),\n                         (x1 + label_size[0], y1), color, -1)\n            cv2.putText(output_frame, label, (x1, y1 - 5),\n                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)\n        \n        return output_frame\n    \n    def _save_intermediate_results(self, output_dir: str, frame_idx: int, \n                                  frame: np.ndarray, frame_result: Dict):\n        """\n        中間結果を保存\n        \n        Args:\n            output_dir: 出力ディレクトリ\n            frame_idx: フレームインデックス\n            frame: 元フレーム\n            frame_result: 処理結果\n        """\n        try:\n            # 処理済みフレームを保存\n            output_frame = self._draw_results(frame, frame_result)\n            frame_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")\n            cv2.imwrite(frame_path, output_frame)\n            \n            # セグメンテーションマスクを保存\n            segments = frame_result.get('segments', [])\n            if segments:\n                mask_dir = os.path.join(output_dir, "masks")\n                os.makedirs(mask_dir, exist_ok=True)\n                self.segmenter.save_masks(segments, mask_dir, frame_idx)\n            \n        except Exception as e:\n            logger.error(f"Error saving intermediate results for frame {frame_idx}: {e}")\n    \n    def _save_results_json(self, output_path: str, all_results: List[Dict]):\n        """\n        処理結果をJSONファイルとして保存\n        \n        Args:\n            output_path: 出力ファイルパス\n            all_results: 全フレームの処理結果\n        """\n        try:\n            # NumPy配列を通常のリストに変換\n            serializable_results = []\n            for frame_result in all_results:\n                serializable_frame = {\n                    'frame_idx': frame_result['frame_idx'],\n                    'detections': [],\n                    'tracks': [],\n                    'segments': []\n                }\n                \n                # 検出結果\n                for det in frame_result.get('detections', []):\n                    serializable_frame['detections'].append({\n                        'bbox': det['bbox'],\n                        'confidence': float(det['confidence']),\n                        'class_id': int(det['class_id'])\n                    })\n                \n                # トラック結果\n                for track in frame_result.get('tracks', []):\n                    serializable_frame['tracks'].append({\n                        'track_id': int(track['track_id']),\n                        'bbox': track['bbox'],\n                        'confidence': float(track['confidence'])\n                    })\n                \n                # セグメンテーション結果\n                for seg in frame_result.get('segments', []):\n                    serializable_frame['segments'].append({\n                        'track_id': int(seg['track_id']),\n                        'bbox': seg['bbox'],\n                        'confidence': float(seg['confidence']),\n                        'area': int(seg['area'])\n                    })\n                \n                serializable_results.append(serializable_frame)\n            \n            # 統計情報を含めて保存\n            output_data = {\n                'stats': self.stats,\n                'results': serializable_results\n            }\n            \n            with open(output_path, 'w', encoding='utf-8') as f:\n                json.dump(output_data, f, indent=2, ensure_ascii=False)\n            \n            logger.info(f"Results saved to: {output_path}")\n            \n        except Exception as e:\n            logger.error(f"Error saving results JSON: {e}")\n    \n    def get_stats(self) -> Dict:\n        """\n        処理統計を取得\n        \n        Returns:\n            統計情報辞書\n        """\n        return self.stats.copy()\n\n\ndef test_video_pipeline():\n    """動画処理パイプラインのテスト関数"""\n    try:\n        # テスト用のダミー動画を作成\n        output_dir = "/home/user/webapp/temp_files"\n        os.makedirs(output_dir, exist_ok=True)\n        \n        test_video_path = os.path.join(output_dir, "test_input.mp4")\n        test_output_path = os.path.join(output_dir, "test_output.mp4")\n        \n        # ダミー動画作成\n        fourcc = cv2.VideoWriter_fourcc(*'mp4v')\n        out = cv2.VideoWriter(test_video_path, fourcc, 10.0, (640, 480))\n        \n        for i in range(30):  # 3秒の動画\n            frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)\n            # 移動する矩形を描画（テスト用人物）\n            x = 100 + i * 5\n            y = 100 + i * 2\n            cv2.rectangle(frame, (x, y), (x + 80, y + 160), (0, 255, 0), -1)\n            out.write(frame)\n        \n        out.release()\n        \n        # パイプラインをテスト\n        pipeline = VideoProcessingPipeline()\n        \n        def progress_callback(current, total, status):\n            print(f"Progress: {current}/{total} - {status}")\n        \n        stats = pipeline.process_video(\n            test_video_path, \n            test_output_path, \n            progress_callback=progress_callback,\n            save_intermediate=True\n        )\n        \n        print("Pipeline test completed successfully!")\n        print(f"Processing stats: {stats}")\n        \n        return True\n        \n    except Exception as e:\n        logger.error(f"Pipeline test failed: {e}")\n        return False\n\n\nif __name__ == "__main__":\n    test_video_pipeline()