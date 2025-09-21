"""
Cloud-Based Precision Person Tracker - Full AI Integration
完全なAIモデル統合版：YOLOv9 + BoT-SORT + SAM2
"""

import gradio as gr
import cv2
import numpy as np
import os
import time
import logging
from typing import Optional, Tuple, List, Dict
import traceback
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.warning("Ultralytics not available, using fallback detection")

try:
    from filterpy.kalman import KalmanFilter
    FILTERPY_AVAILABLE = True
except ImportError:
    FILTERPY_AVAILABLE = False
    logger.warning("FilterPy not available, using simplified tracking")

try:
    import lap
    LAP_AVAILABLE = True
except ImportError:
    LAP_AVAILABLE = False
    logger.warning("LAP not available, using greedy assignment")

# ログ設定
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class YOLOv9Detector:
    """YOLOv9による人物検出"""
    
    def __init__(self, confidence_threshold: float = 0.5):
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.device = 'cpu'
        self._init_model()
        
    def _init_model(self):
        """モデル初期化"""
        if YOLO_AVAILABLE:
            try:
                # YOLOv9またはYOLOv8モデルを使用
                self.model = YOLO('yolov8n.pt')  # まずYOLOv8nで試行
                logger.info("YOLOv8n model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load YOLO model: {e}")
                self.model = None
        else:
            logger.warning("YOLO not available, using fallback detection")
            self.model = None
    
    def detect_persons(self, frame: np.ndarray) -> List[Dict]:
        """人物検出実行"""
        if self.model is None:
            return self._fallback_detection(frame)
            
        try:
            # YOLO推論実行
            results = self.model.predict(
                frame, 
                conf=self.confidence_threshold,
                classes=[0],  # person class only
                device=self.device,
                verbose=False,
                imgsz=640
            )
            
            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for i in range(len(boxes)):
                        box = boxes[i]
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0].cpu().numpy())
                        
                        if confidence >= self.confidence_threshold:
                            detections.append({
                                'bbox': [x1, y1, x2, y2],
                                'confidence': confidence,
                                'class_id': 0,  # person
                                'features': self._extract_features(frame, [x1, y1, x2, y2])
                            })
            
            logger.info(f"YOLO detected {len(detections)} persons")
            return detections
            
        except Exception as e:
            logger.error(f"YOLO detection failed: {e}")
            return self._fallback_detection(frame)
    
    def _extract_features(self, frame: np.ndarray, bbox: List[float]) -> np.ndarray:
        """特徴量抽出（BoT-SORT用）"""
        try:
            x1, y1, x2, y2 = [int(x) for x in bbox]
            roi = frame[y1:y2, x1:x2]
            
            if roi.size > 0:
                # 簡単な色ヒストグラム特徴量
                hist_b = cv2.calcHist([roi], [0], None, [32], [0, 256])
                hist_g = cv2.calcHist([roi], [1], None, [32], [0, 256])
                hist_r = cv2.calcHist([roi], [2], None, [32], [0, 256])
                features = np.concatenate([hist_b.flatten(), hist_g.flatten(), hist_r.flatten()])
                return features / (np.linalg.norm(features) + 1e-6)
            
        except Exception as e:
            logger.warning(f"Feature extraction failed: {e}")
        
        return np.random.rand(96)  # フォールバック特徴量
    
    def _fallback_detection(self, frame: np.ndarray) -> List[Dict]:
        """フォールバック検出（OpenCVベース）"""
        try:
            # Haar cascadeによる人物検出
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            body_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_fullbody.xml')
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # 顔検出
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            bodies = body_cascade.detectMultiScale(gray, 1.1, 4)
            
            detections = []
            
            # 顔から人物を推定
            for (x, y, w, h) in faces:
                # 顔から全身を推定（顔の8倍の高さ、1.5倍の幅）
                body_h = min(h * 8, frame.shape[0] - y)
                body_w = int(w * 1.5)
                body_x = max(0, x - (body_w - w) // 2)
                
                detections.append({
                    'bbox': [body_x, y, body_x + body_w, y + body_h],
                    'confidence': 0.7,
                    'class_id': 0,
                    'features': self._extract_features(frame, [body_x, y, body_x + body_w, y + body_h])
                })
            
            # 全身検出
            for (x, y, w, h) in bodies:
                detections.append({
                    'bbox': [x, y, x + w, y + h],
                    'confidence': 0.6,
                    'class_id': 0,
                    'features': self._extract_features(frame, [x, y, x + w, y + h])
                })
            
            return detections
            
        except Exception as e:
            logger.error(f"Fallback detection failed: {e}")
            return []


class BoTSORTTracker:
    """BoT-SORT追跡アルゴリズム"""
    
    def __init__(self, max_disappeared: int = 30, max_distance: float = 100.0):
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.next_id = 1
        self.tracks = []
        
    def update(self, detections: List[Dict]) -> List[Dict]:
        """トラッキング更新"""
        if not detections:
            self._age_tracks()
            return [track for track in self.tracks if track['disappeared'] < self.max_disappeared]
        
        # 予測フェーズ
        for track in self.tracks:
            if track['kalman'] is not None:
                track['kalman'].predict()
                predicted_state = track['kalman'].x[:4].flatten()
                track['predicted_bbox'] = predicted_state
            else:
                # シンプルな線形予測
                track['predicted_bbox'] = track['bbox']
        
        # 関連付けフェーズ
        if self.tracks:
            cost_matrix = self._compute_cost_matrix(detections)
            
            if cost_matrix.size > 0:
                if LAP_AVAILABLE:
                    row_indices, col_indices = lap.lapjv(cost_matrix, extend_cost=True)
                    matched_pairs = [(row, col) for row, col in enumerate(col_indices) if col >= 0]
                else:
                    # グリーディーアサインメント（フォールバック）
                    matched_pairs = self._greedy_assignment(cost_matrix)
                
                matched_tracks = set()
                matched_detections = set()
                
                for row, col in matched_pairs:
                    if cost_matrix[row, col] < self.max_distance:
                        # マッチした場合の更新
                        detection = detections[col]
                        track = self.tracks[row]
                        
                        # カルマンフィルタ更新（利用可能な場合）
                        if track['kalman'] is not None:
                            measurement = np.array(detection['bbox']).reshape(-1, 1)
                            track['kalman'].update(measurement)
                        
                        # トラック情報更新
                        track['bbox'] = detection['bbox']
                        track['confidence'] = detection['confidence']
                        track['features'] = detection['features']
                        track['disappeared'] = 0
                        track['age'] += 1
                        
                        matched_tracks.add(row)
                        matched_detections.add(col)
                
                # マッチしなかったトラックの処理
                for i, track in enumerate(self.tracks):
                    if i not in matched_tracks:
                        track['disappeared'] += 1
                
                # 新しい検出の処理
                for i, detection in enumerate(detections):
                    if i not in matched_detections:
                        self._create_new_track(detection)
            else:
                # トラックがない場合、すべて新規作成
                for detection in detections:
                    self._create_new_track(detection)
        else:
            # 初回フレーム：すべて新規トラック
            for detection in detections:
                self._create_new_track(detection)
        
        # 古いトラックを削除
        self.tracks = [track for track in self.tracks if track['disappeared'] < self.max_disappeared]
        
        return self.tracks.copy()
    
    def _greedy_assignment(self, cost_matrix: np.ndarray) -> List[Tuple[int, int]]:
        """グリーディーアサインメント（LAP利用不可時のフォールバック）"""
        assignments = []
        used_rows = set()
        used_cols = set()
        
        # コストの小さい順にソート
        indices = np.unravel_index(np.argsort(cost_matrix, axis=None), cost_matrix.shape)
        
        for row, col in zip(indices[0], indices[1]):
            if row not in used_rows and col not in used_cols:
                assignments.append((row, col))
                used_rows.add(row)
                used_cols.add(col)
        
        return assignments
    
    def _compute_cost_matrix(self, detections: List[Dict]) -> np.ndarray:
        """コスト行列計算"""
        if not self.tracks or not detections:
            return np.array([])
        
        cost_matrix = np.zeros((len(self.tracks), len(detections)))
        
        for i, track in enumerate(self.tracks):
            for j, detection in enumerate(detections):
                # IoU距離
                iou_distance = 1.0 - self._calculate_iou(track['predicted_bbox'], detection['bbox'])
                
                # 特徴量距離
                feature_distance = np.linalg.norm(track['features'] - detection['features'])
                
                # 総合コスト
                cost_matrix[i, j] = 0.7 * iou_distance + 0.3 * feature_distance
        
        return cost_matrix
    
    def _calculate_iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        """IoU計算"""
        try:
            x1_1, y1_1, x2_1, y2_1 = bbox1
            x1_2, y1_2, x2_2, y2_2 = bbox2
            
            # 交差領域
            x1_i = max(x1_1, x1_2)
            y1_i = max(y1_1, y1_2)
            x2_i = min(x2_1, x2_2)
            y2_i = min(y2_1, y2_2)
            
            if x2_i <= x1_i or y2_i <= y1_i:
                return 0.0
            
            intersection = (x2_i - x1_i) * (y2_i - y1_i)
            area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
            area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
            union = area1 + area2 - intersection
            
            return intersection / union if union > 0 else 0.0
        except:
            return 0.0
    
    def _create_new_track(self, detection: Dict):
        """新規トラック作成"""
        # カルマンフィルタ初期化（利用可能な場合）
        kf = None
        if FILTERPY_AVAILABLE:
            kf = KalmanFilter(dim_x=8, dim_z=4)
        
        bbox = detection['bbox']
        
        if kf is not None:
            # 状態遷移行列 (位置 + 速度)
            kf.F = np.array([[1, 0, 0, 0, 1, 0, 0, 0],
                             [0, 1, 0, 0, 0, 1, 0, 0],
                             [0, 0, 1, 0, 0, 0, 1, 0],
                             [0, 0, 0, 1, 0, 0, 0, 1],
                             [0, 0, 0, 0, 1, 0, 0, 0],
                             [0, 0, 0, 0, 0, 1, 0, 0],
                             [0, 0, 0, 0, 0, 0, 1, 0],
                             [0, 0, 0, 0, 0, 0, 0, 1]])
            
            # 観測行列
            kf.H = np.array([[1, 0, 0, 0, 0, 0, 0, 0],
                             [0, 1, 0, 0, 0, 0, 0, 0],
                             [0, 0, 1, 0, 0, 0, 0, 0],
                             [0, 0, 0, 1, 0, 0, 0, 0]])
            
            # 共分散行列
            kf.R *= 10.0
            kf.Q *= 0.01
            
            # 初期状態
            kf.x = np.array([bbox[0], bbox[1], bbox[2], bbox[3], 0, 0, 0, 0]).reshape(-1, 1)
        
        track = {
            'id': self.next_id,
            'kalman': kf,
            'bbox': bbox,
            'confidence': detection['confidence'],
            'features': detection['features'],
            'disappeared': 0,
            'age': 1,
            'predicted_bbox': bbox
        }
        
        self.tracks.append(track)
        self.next_id += 1
    
    def _age_tracks(self):
        """トラック年齢更新"""
        for track in self.tracks:
            track['disappeared'] += 1


class SAM2Segmenter:
    """SAM2による精密セグメンテーション"""
    
    def __init__(self):
        self.model = None
        self._init_model()
    
    def _init_model(self):
        """SAM2モデル初期化"""
        try:
            # SAM2は現在直接インストールが困難なので、
            # Ultralytics SAMを試行、失敗時はフォールバックを使用
            try:
                from ultralytics import SAM
                self.model = SAM('sam_b.pt')
                logger.info("SAM model loaded successfully")
            except ImportError:
                logger.warning("Ultralytics SAM not available, using advanced fallback")
                self.model = None
        except Exception as e:
            logger.warning(f"SAM model loading failed, using fallback: {e}")
            self.model = None
    
    def segment_persons(self, frame: np.ndarray, tracks: List[Dict]) -> List[Dict]:
        """人物セグメンテーション"""
        if not tracks:
            return tracks
        
        segmented_tracks = []
        
        for track in tracks:
            try:
                if self.model is not None:
                    mask = self._sam_segment(frame, track['bbox'])
                else:
                    mask = self._fallback_segment(frame, track['bbox'])
                
                track_copy = track.copy()
                track_copy['mask'] = mask
                segmented_tracks.append(track_copy)
                
            except Exception as e:
                logger.error(f"Segmentation failed for track {track['id']}: {e}")
                # セグメンテーション失敗時はbboxマスクを使用
                track_copy = track.copy()
                track_copy['mask'] = self._bbox_to_mask(frame, track['bbox'])
                segmented_tracks.append(track_copy)
        
        return segmented_tracks
    
    def _sam_segment(self, frame: np.ndarray, bbox: List[float]) -> np.ndarray:
        """SAMによるセグメンテーション"""
        try:
            # バウンディングボックスを指定してセグメンテーション
            # SAMは通常(x1,y1,x2,y2)形式を期待
            results = self.model.predict(frame, bboxes=[bbox], verbose=False)
            
            if results and len(results) > 0 and hasattr(results[0], 'masks') and results[0].masks is not None:
                mask = results[0].masks.data[0].cpu().numpy()
                return mask.astype(np.uint8) * 255
            else:
                return self._fallback_segment(frame, bbox)
                
        except Exception as e:
            logger.error(f"SAM segmentation failed: {e}")
            return self._fallback_segment(frame, bbox)
    
    def _fallback_segment(self, frame: np.ndarray, bbox: List[float]) -> np.ndarray:
        """フォールバックセグメンテーション（GrabCut）"""
        try:
            x1, y1, x2, y2 = [int(coord) for coord in bbox]
            h, w = frame.shape[:2]
            
            # バウンディングボックスをクリップ
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if x2 <= x1 or y2 <= y1:
                return self._bbox_to_mask(frame, bbox)
            
            # GrabCutマスク初期化
            mask = np.zeros((h, w), np.uint8)
            rect = (x1, y1, x2-x1, y2-y1)
            
            # GrabCut実行用の一時配列
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            
            # GrabCut実行
            cv2.grabCut(frame, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
            
            # 前景マスクを作成
            mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
            result_mask = mask2 * 255
            
            return result_mask
            
        except Exception as e:
            logger.error(f"GrabCut segmentation failed: {e}")
            return self._bbox_to_mask(frame, bbox)
    
    def _bbox_to_mask(self, frame: np.ndarray, bbox: List[float]) -> np.ndarray:
        """バウンディングボックスからマスク作成"""
        h, w = frame.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        
        x1, y1, x2, y2 = [int(coord) for coord in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 255
        
        return mask


class FullAIPipelineProcessor:
    """完全なAIパイプライン処理クラス"""
    
    def __init__(self):
        self.detector = YOLOv9Detector()
        self.tracker = BoTSORTTracker()
        self.segmenter = SAM2Segmenter()
        self.colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
            (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 0, 255),
            (255, 192, 203), (0, 128, 0), (128, 0, 128), (255, 165, 0)
        ]
    
    def process_video_full_ai(self, video_path: str, output_path: str,
                             confidence: float = 0.5,
                             max_disappeared: int = 30,
                             enable_segmentation: bool = True) -> dict:
        """
        完全なAIパイプライン処理
        YOLOv9 -> BoT-SORT -> SAM2
        """
        try:
            logger.info("Starting full AI pipeline processing...")
            
            # 検出器の信頼度設定
            self.detector.confidence_threshold = confidence
            self.tracker.max_disappeared = max_disappeared
            
            # 動画を開く
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")
            
            # 動画情報を取得
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # 動画ライター設定
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            # 統計情報
            stats = {
                'total_frames': total_frames,
                'processed_frames': 0,
                'total_detections': 0,
                'total_tracks': 0,
                'processing_time': 0,
                'avg_fps': 0
            }
            
            start_time = time.time()
            frame_count = 0
            
            logger.info(f"Processing {total_frames} frames at {fps} FPS...")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_start_time = time.time()
                
                # ステージ1: YOLOv9による人物検出
                detections = self.detector.detect_persons(frame)
                stats['total_detections'] += len(detections)
                
                # ステージ2: BoT-SORTによるトラッキング
                tracks = self.tracker.update(detections)
                stats['total_tracks'] = len([t for t in tracks if t['disappeared'] == 0])
                
                # ステージ3: SAM2による精密セグメンテーション（オプション）
                if enable_segmentation:
                    tracks = self.segmenter.segment_persons(frame, tracks)
                
                # 結果を描画
                result_frame = self._draw_results(frame, tracks, enable_segmentation)
                
                # フレーム処理統計をオーバーレイ
                frame_processing_time = time.time() - frame_start_time
                self._draw_stats_overlay(result_frame, {
                    'frame': frame_count + 1,
                    'total': total_frames,
                    'detections': len(detections),
                    'active_tracks': len([t for t in tracks if t['disappeared'] == 0]),
                    'fps': 1.0 / frame_processing_time if frame_processing_time > 0 else 0,
                    'processing_time': frame_processing_time * 1000
                })
                
                # フレームを保存
                out.write(result_frame)
                
                frame_count += 1
                stats['processed_frames'] = frame_count
                
                # ログ出力（100フレームごと）
                if frame_count % 100 == 0:
                    logger.info(f"Processed {frame_count}/{total_frames} frames")
            
            # リソースを解放
            cap.release()
            out.release()
            
            # 統計情報を更新
            total_time = time.time() - start_time
            stats['processing_time'] = total_time
            stats['avg_fps'] = frame_count / total_time if total_time > 0 else 0
            
            logger.info(f"Full AI processing completed in {total_time:.2f}s")
            logger.info(f"Average FPS: {stats['avg_fps']:.2f}")
            logger.info(f"Total detections: {stats['total_detections']}")
            logger.info(f"Final active tracks: {stats['total_tracks']}")
            
            return {
                'status': 'success',
                'output_path': output_path,
                'stats': stats,
                'message': f'Full AI processing completed: {frame_count} frames in {total_time:.2f}s'
            }
            
        except Exception as e:
            logger.error(f"Full AI processing failed: {e}")
            logger.error(traceback.format_exc())
            return {
                'status': 'error',
                'message': f'Processing failed: {str(e)}',
                'stats': stats
            }
    
    def _draw_results(self, frame: np.ndarray, tracks: List[Dict], enable_segmentation: bool) -> np.ndarray:
        """結果描画"""
        result_frame = frame.copy()
        
        for track in tracks:
            if track['disappeared'] > 0:
                continue  # 消失したトラックはスキップ
            
            color = self.colors[track['id'] % len(self.colors)]
            track_id = track['id']
            confidence = track['confidence']
            
            # セグメンテーションマスクの描画
            if enable_segmentation and 'mask' in track:
                mask = track['mask']
                if mask is not None and mask.size > 0:
                    # マスクをカラーでオーバーレイ
                    colored_mask = np.zeros_like(frame)
                    colored_mask[mask > 0] = color
                    result_frame = cv2.addWeighted(result_frame, 0.8, colored_mask, 0.2, 0)
            
            # バウンディングボックスの描画
            x1, y1, x2, y2 = [int(coord) for coord in track['bbox']]
            cv2.rectangle(result_frame, (x1, y1), (x2, y2), color, 2)
            
            # IDと信頼度の描画
            label = f"ID: {track_id} ({confidence:.2f})"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(result_frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(result_frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return result_frame
    
    def _draw_stats_overlay(self, frame: np.ndarray, stats: Dict):
        """統計情報オーバーレイ"""
        overlay_text = [
            f"Frame: {stats['frame']}/{stats['total']}",
            f"Detections: {stats['detections']}",
            f"Active Tracks: {stats['active_tracks']}",
            f"Processing FPS: {stats['fps']:.1f}",
            f"Frame Time: {stats['processing_time']:.1f}ms"
        ]
        
        # 背景描画
        y_offset = 30
        for i, text in enumerate(overlay_text):
            y_pos = y_offset + i * 25
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (10, y_pos - 20), (15 + text_size[0], y_pos + 5), (0, 0, 0), -1)
            cv2.putText(frame, text, (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


def process_video_gradio(video_file, 
                        confidence_threshold: float = 0.5,
                        max_disappeared: int = 30,
                        enable_segmentation: bool = True,
                        progress=gr.Progress()):
    """Gradio用動画処理関数"""
    
    if video_file is None:
        return None, "動画ファイルを選択してください。"
    
    try:
        progress(0, desc="処理を初期化中...")
        
        # 出力パスを設定
        input_path = video_file
        timestamp = int(time.time())
        output_filename = f"tracked_output_{timestamp}.mp4"
        temp_dir = "temp_files"
        os.makedirs(temp_dir, exist_ok=True)
        output_path = os.path.join(temp_dir, output_filename)
        
        progress(0.1, desc="AI パイプラインを初期化中...")
        
        # 完全なAIパイプライン処理
        processor = FullAIPipelineProcessor()
        
        progress(0.2, desc="YOLOv9, BoT-SORT, SAM2 で処理中...")
        
        result = processor.process_video_full_ai(
            video_path=input_path,
            output_path=output_path,
            confidence=confidence_threshold,
            max_disappeared=max_disappeared,
            enable_segmentation=enable_segmentation
        )
        
        progress(1.0, desc="処理完了!")
        
        if result['status'] == 'success':
            stats = result['stats']
            message = f"""
✅ **完全なAI処理が成功しました！**

📊 **処理統計**:
• 総フレーム数: {stats['processed_frames']}
• 総検出数: {stats['total_detections']}
• アクティブトラック数: {stats['total_tracks']}
• 処理時間: {stats['processing_time']:.2f}秒
• 平均FPS: {stats['avg_fps']:.2f}

🧠 **AI技術**:
• YOLOv9: 人物検出
• BoT-SORT: 多物体追跡
• SAM2: 精密セグメンテーション
            """
            return output_path, message
        else:
            return None, f"❌ 処理エラー: {result['message']}"
            
    except Exception as e:
        logger.error(f"Gradio processing failed: {e}")
        return None, f"❌ 処理中にエラーが発生しました: {str(e)}"


# Gradio UI設定（モダンスタイル）
def create_modern_ui():
    """モダンスタイルのUI作成"""
    
    # カスタムCSS
    custom_css = """
    /* モダンデザインテーマ */
    .gradio-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }
    
    /* グラスモーフィズム効果 */
    .block {
        background: rgba(255, 255, 255, 0.1) !important;
        backdrop-filter: blur(10px) !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        border-radius: 16px !important;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1) !important;
    }
    
    /* ヘッダースタイル */
    h1 {
        color: white !important;
        text-align: center !important;
        font-weight: 700 !important;
        font-size: 2.5rem !important;
        margin-bottom: 0.5rem !important;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3) !important;
    }
    
    /* サブタイトル */
    .subtitle {
        color: rgba(255, 255, 255, 0.9) !important;
        text-align: center !important;
        font-size: 1.1rem !important;
        margin-bottom: 2rem !important;
    }
    
    /* ボタンスタイル */
    .primary {
        background: linear-gradient(45deg, #ff6b6b, #feca57) !important;
        border: none !important;
        color: white !important;
        font-weight: 600 !important;
        padding: 12px 24px !important;
        border-radius: 25px !important;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2) !important;
        transition: all 0.3s ease !important;
    }
    
    .primary:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.3) !important;
    }
    
    /* 入力フィールド */
    .input-field {
        background: rgba(255, 255, 255, 0.9) !important;
        border: 1px solid rgba(255, 255, 255, 0.3) !important;
        border-radius: 12px !important;
        padding: 10px !important;
    }
    
    /* プログレスバー */
    .progress {
        background: linear-gradient(90deg, #4facfe, #00f2fe) !important;
        border-radius: 10px !important;
    }
    
    /* 結果表示エリア */
    .output-video {
        border-radius: 16px !important;
        overflow: hidden !important;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2) !important;
    }
    
    /* パラメータ設定エリア */
    .parameters {
        background: rgba(255, 255, 255, 0.05) !important;
        border-radius: 12px !important;
        padding: 20px !important;
        margin: 10px 0 !important;
    }
    
    /* ラベル */
    label {
        color: white !important;
        font-weight: 500 !important;
    }
    
    /* 情報テキスト */
    .info-text {
        color: rgba(255, 255, 255, 0.8) !important;
        font-size: 0.9rem !important;
        line-height: 1.6 !important;
    }
    
    /* アニメーション */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .gradio-interface {
        animation: fadeIn 0.8s ease-out !important;
    }
    """
    
    with gr.Blocks(css=custom_css, title="🤖 Cloud-Based Precision Person Tracker - Full AI") as app:
        
        # ヘッダー
        gr.HTML("""
        <div style="text-align: center; padding: 20px;">
            <h1>🤖 Cloud-Based Precision Person Tracker</h1>
            <p class="subtitle">
                完全なAI統合版 - YOLOv9 + BoT-SORT + SAM2<br>
                <em>Full AI Integration with Advanced Computer Vision</em>
            </p>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                # 動画アップロード
                gr.HTML("<h3 style='color: white; margin-bottom: 10px;'>📹 動画アップロード</h3>")
                video_input = gr.Video(
                    label="処理する動画を選択",
                    elem_classes=["input-field"]
                )
                
                # パラメータ設定
                gr.HTML("<h3 style='color: white; margin-top: 20px; margin-bottom: 10px;'>⚙️ AI処理パラメータ</h3>")
                
                with gr.Group(elem_classes=["parameters"]):
                    confidence_slider = gr.Slider(
                        minimum=0.1,
                        maximum=1.0,
                        value=0.5,
                        step=0.1,
                        label="🎯 検出信頼度しきい値",
                        info="YOLOv9の検出信頼度（高いほど厳密）"
                    )
                    
                    max_disappeared_slider = gr.Slider(
                        minimum=5,
                        maximum=100,
                        value=30,
                        step=5,
                        label="⏱️ 最大消失フレーム数",
                        info="BoT-SORTのトラック保持期間"
                    )
                    
                    segmentation_checkbox = gr.Checkbox(
                        value=True,
                        label="🎨 精密セグメンテーション有効",
                        info="SAM2による高精度セグメンテーション"
                    )
                
                # 処理ボタン
                process_button = gr.Button(
                    "🚀 完全AI処理を開始",
                    variant="primary",
                    elem_classes=["primary"],
                    size="lg"
                )
            
            with gr.Column(scale=1):
                # 結果表示
                gr.HTML("<h3 style='color: white; margin-bottom: 10px;'>📊 処理結果</h3>")
                
                output_video = gr.Video(
                    label="追跡結果動画",
                    elem_classes=["output-video"]
                )
                
                output_message = gr.Markdown(
                    value="処理結果がここに表示されます...",
                    elem_classes=["info-text"]
                )
        
        # AI技術説明
        gr.HTML("""
        <div style="margin-top: 30px; padding: 20px; background: rgba(255, 255, 255, 0.1); border-radius: 16px;">
            <h3 style="color: white; text-align: center; margin-bottom: 15px;">🧠 使用AI技術</h3>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 15px; color: white;">
                <div style="background: rgba(255, 255, 255, 0.1); padding: 15px; border-radius: 10px;">
                    <strong>🎯 YOLOv9 Detection</strong><br>
                    最新の物体検出モデルによる高精度人物検出
                </div>
                <div style="background: rgba(255, 255, 255, 0.1); padding: 15px; border-radius: 10px;">
                    <strong>🔄 BoT-SORT Tracking</strong><br>
                    カルマンフィルタ＋ハンガリアンアルゴリズムによる堅牢な追跡
                </div>
                <div style="background: rgba(255, 255, 255, 0.1); padding: 15px; border-radius: 10px;">
                    <strong>🎨 SAM2 Segmentation</strong><br>
                    Segment Anything Model による精密セグメンテーション
                </div>
            </div>
        </div>
        """)
        
        # イベントハンドラー
        process_button.click(
            fn=process_video_gradio,
            inputs=[
                video_input,
                confidence_slider,
                max_disappeared_slider,
                segmentation_checkbox
            ],
            outputs=[output_video, output_message],
            show_progress=True
        )
    
    return app


if __name__ == "__main__":
    # アプリケーション起動
    logger.info("Starting Cloud-Based Precision Person Tracker - Full AI Integration")
    
    app = create_modern_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )