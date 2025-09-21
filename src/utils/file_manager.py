"""
ファイル管理ユーティリティ
"""

import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Optional, Tuple
import logging
import time
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FileManager:
    """ファイル管理クラス"""
    
    def __init__(self, temp_dir: str = "temp_files", cleanup_hours: int = 24):
        """
        ファイルマネージャの初期化
        
        Args:
            temp_dir: 一時ファイル用ディレクトリ
            cleanup_hours: ファイル自動削除までの時間（時間単位）
        """
        self.temp_dir = temp_dir
        self.cleanup_hours = cleanup_hours
        
        # 一時ディレクトリを作成
        os.makedirs(self.temp_dir, exist_ok=True)
        
        logger.info(f"FileManager initialized with temp_dir: {self.temp_dir}")
    
    def save_uploaded_file(self, uploaded_file) -> Tuple[str, str]:
        """
        アップロードされたファイルを一時ディレクトリに保存
        
        Args:
            uploaded_file: Gradioのアップロードファイルオブジェクト
        
        Returns:
            (保存されたファイルパス, ファイルID)
        """
        try:
            # 一意のファイルIDを生成
            file_id = str(uuid.uuid4())
            
            # 元のファイル名と拡張子を取得
            if hasattr(uploaded_file, 'name'):\n                original_filename = os.path.basename(uploaded_file.name)\n            else:\n                original_filename = os.path.basename(str(uploaded_file))\n            \n            file_ext = os.path.splitext(original_filename)[1]\n            \n            # 新しいファイル名を生成\n            new_filename = f"{file_id}{file_ext}"\n            file_path = os.path.join(self.temp_dir, new_filename)\n            \n            # ファイルをコピー\n            if isinstance(uploaded_file, str):\n                # ファイルパスが渡された場合\n                shutil.copy2(uploaded_file, file_path)\n            else:\n                # ファイルオブジェクトの場合\n                shutil.copy2(uploaded_file.name, file_path)\n            \n            logger.info(f"File saved: {original_filename} -> {file_path}")\n            \n            return file_path, file_id\n            \n        except Exception as e:\n            logger.error(f"Error saving uploaded file: {e}")\n            raise\n    \n    def get_output_path(self, file_id: str, suffix: str = "_processed") -> str:\n        """\n        出力ファイルのパスを生成\n        \n        Args:\n            file_id: ファイルID\n            suffix: ファイル名サフィックス\n        \n        Returns:\n            出力ファイルパス\n        """\n        output_filename = f"{file_id}{suffix}.mp4"\n        return os.path.join(self.temp_dir, output_filename)\n    \n    def cleanup_old_files(self):\n        """\n        古いファイルを削除\n        """\n        try:\n            cutoff_time = datetime.now() - timedelta(hours=self.cleanup_hours)\n            cutoff_timestamp = cutoff_time.timestamp()\n            \n            deleted_count = 0\n            \n            for filename in os.listdir(self.temp_dir):\n                file_path = os.path.join(self.temp_dir, filename)\n                \n                # ファイルの作成時刻をチェック\n                if os.path.isfile(file_path):\n                    file_time = os.path.getctime(file_path)\n                    \n                    if file_time < cutoff_timestamp:\n                        try:\n                            os.remove(file_path)\n                            deleted_count += 1\n                            logger.debug(f"Deleted old file: {filename}")\n                        except Exception as e:\n                            logger.error(f"Error deleting file {filename}: {e}")\n            \n            if deleted_count > 0:\n                logger.info(f"Cleaned up {deleted_count} old files")\n            \n        except Exception as e:\n            logger.error(f"Error during file cleanup: {e}")\n    \n    def delete_file(self, file_path: str) -> bool:\n        """\n        特定のファイルを削除\n        \n        Args:\n            file_path: 削除するファイルのパス\n        \n        Returns:\n            削除成功の可否\n        """\n        try:\n            if os.path.exists(file_path):\n                os.remove(file_path)\n                logger.info(f"File deleted: {file_path}")\n                return True\n            return False\n            \n        except Exception as e:\n            logger.error(f"Error deleting file {file_path}: {e}")\n            return False\n    \n    def get_file_info(self, file_path: str) -> dict:\n        """\n        ファイル情報を取得\n        \n        Args:\n            file_path: ファイルパス\n        \n        Returns:\n            ファイル情報辞書\n        """\n        try:\n            if not os.path.exists(file_path):\n                return {}\n            \n            stat = os.stat(file_path)\n            \n            return {\n                'size_bytes': stat.st_size,\n                'size_mb': stat.st_size / (1024 * 1024),\n                'created_time': datetime.fromtimestamp(stat.st_ctime),\n                'modified_time': datetime.fromtimestamp(stat.st_mtime),\n                'filename': os.path.basename(file_path),\n                'extension': os.path.splitext(file_path)[1]\n            }\n            \n        except Exception as e:\n            logger.error(f"Error getting file info for {file_path}: {e}")\n            return {}\n    \n    def validate_video_file(self, file_path: str) -> Tuple[bool, str]:\n        """\n        動画ファイルの妥当性をチェック\n        \n        Args:\n            file_path: 動画ファイルのパス\n        \n        Returns:\n            (妥当性, エラーメッセージ)\n        """\n        try:\n            import cv2\n            \n            # ファイルの存在チェック\n            if not os.path.exists(file_path):\n                return False, "ファイルが存在しません"\n            \n            # ファイルサイズチェック\n            file_info = self.get_file_info(file_path)\n            if file_info.get('size_mb', 0) > 500:  # 500MB制限\n                return False, "ファイルサイズが大きすぎます（500MB以下にしてください）"\n            \n            # 拡張子チェック\n            valid_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv']\n            file_ext = file_info.get('extension', '').lower()\n            if file_ext not in valid_extensions:\n                return False, f"サポートされていないファイル形式です。対応形式: {', '.join(valid_extensions)}"\n            \n            # OpenCVで動画ファイルの読み込みテスト\n            cap = cv2.VideoCapture(file_path)\n            if not cap.isOpened():\n                cap.release()\n                return False, "動画ファイルを開けません。ファイルが破損している可能性があります"\n            \n            # 基本的な動画情報を取得\n            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))\n            fps = cap.get(cv2.CAP_PROP_FPS)\n            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))\n            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))\n            \n            cap.release()\n            \n            # 基本的な妥当性チェック\n            if frame_count <= 0:\n                return False, "動画にフレームが含まれていません"\n            \n            if fps <= 0:\n                return False, "無効なフレームレートです"\n            \n            if width <= 0 or height <= 0:\n                return False, "無効な動画サイズです"\n            \n            # 動画の長さチェック（10分以下）\n            duration_seconds = frame_count / fps\n            if duration_seconds > 600:  # 10分\n                return False, "動画が長すぎます（10分以下にしてください）"\n            \n            logger.info(f"Video validation passed: {width}x{height}, {frame_count} frames, {fps:.2f} fps, {duration_seconds:.1f}s")\n            \n            return True, "OK"\n            \n        except Exception as e:\n            logger.error(f"Error validating video file {file_path}: {e}")\n            return False, f"動画ファイルの検証中にエラーが発生しました: {str(e)}"\n    \n    def get_temp_dir_usage(self) -> dict:\n        """\n        一時ディレクトリの使用状況を取得\n        \n        Returns:\n            使用状況情報\n        """\n        try:\n            total_size = 0\n            file_count = 0\n            \n            for filename in os.listdir(self.temp_dir):\n                file_path = os.path.join(self.temp_dir, filename)\n                if os.path.isfile(file_path):\n                    total_size += os.path.getsize(file_path)\n                    file_count += 1\n            \n            return {\n                'total_size_bytes': total_size,\n                'total_size_mb': total_size / (1024 * 1024),\n                'file_count': file_count,\n                'temp_dir': self.temp_dir\n            }\n            \n        except Exception as e:\n            logger.error(f"Error getting temp dir usage: {e}")\n            return {\n                'total_size_bytes': 0,\n                'total_size_mb': 0,\n                'file_count': 0,\n                'temp_dir': self.temp_dir\n            }\n\n\n# グローバルファイルマネージャインスタンス\nfile_manager = FileManager()\n\n\ndef cleanup_files_periodically():\n    """\n    定期的なファイルクリーンアップ（バックグラウンドタスク用）\n    """\n    import threading\n    import time\n    \n    def cleanup_task():\n        while True:\n            try:\n                file_manager.cleanup_old_files()\n                time.sleep(3600)  # 1時間ごとに実行\n            except Exception as e:\n                logger.error(f"Error in periodic cleanup: {e}")\n                time.sleep(3600)  # エラーが発生しても継続\n    \n    cleanup_thread = threading.Thread(target=cleanup_task, daemon=True)\n    cleanup_thread.start()\n    logger.info("Periodic file cleanup started")