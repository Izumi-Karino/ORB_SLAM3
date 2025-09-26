"""
以下のファイルが同じフォルダに保存されている。
depth data/0_1756789671374.bin
images data/0_1756789671374.jpg
confidence data/0_1756789671374.png
depth data/1_1756789671458.bin
...

_以降がmillisecond単位のtimestamp
これを秒単位に変換する
tgt_dir/depth/1756789671.374.png
tgt_dir/images/175678967.1374.jpg
tgt_dir/confidence/1756789671.374.png
tgt_dir/depth/1756789671.458.png
...

この際、depthは1024x768にupscale
imagesは1024x768にdownscale
confidenceは1024x768にupscale

"""

import os
import glob
import cv2
import numpy as np

# src_dir = "/home/karino/Downloads/NextInoviPhoneUraseData"
# tgt_dir = "/home/karino/datasets/rgbd/OrbSLAM3nextInoviPhoneUrase_converted"

src_dir = "/home/karino/datasets/next_inov_yutti_usual"
tgt_dir = "/home/karino/datasets/rgbd/OrbSLAM3next_inov_yutti_usual"

os.makedirs(tgt_dir, exist_ok=True)

# 各データタイプのディレクトリを作成
for data_type in ['depth', 'images', 'confidence']:
    os.makedirs(os.path.join(tgt_dir, data_type), exist_ok=True)

def convert_timestamp(filename):
    """
    ファイル名からタイムスタンプを抽出し、ミリ秒から秒に変換する
    例: 0_1756789671374.bin -> 1756789671.374
    """
    # ファイル名から拡張子を除く
    name_without_ext = os.path.splitext(filename)[0]
    # _以降のタイムスタンプ部分を取得
    timestamp_ms = name_without_ext.split('_')[-1]
    # ミリ秒を秒に変換（小数点以下3桁）
    timestamp_sec = float(timestamp_ms) / 1000.0
    return timestamp_sec

def process_depth_file(src_path, tgt_path, confidence_path=None):
    """
    depthファイルを処理して1024x768にupscale
    confidenceが2以下のdepthは0にする
    """
    # .binファイルを読み込み（float32として）
    depth_data = np.fromfile(src_path, dtype=np.float32)
    height, width = 192, 256
    depth_data = depth_data.reshape((height, width))
    
    # 1024x768にupscale
    depth_resized = cv2.resize(depth_data, (1024, 768), interpolation=cv2.INTER_NEAREST)
    
    # confidenceデータがある場合、confidenceが2以下のdepthを0にする
    if confidence_path and os.path.exists(confidence_path):
        conf = cv2.imread(confidence_path, cv2.IMREAD_GRAYSCALE)
        if conf is not None:
            # confidenceを1024x768にupscale
            conf_resized = cv2.resize(conf, (1024, 768), interpolation=cv2.INTER_NEAREST)
            # confidenceが127以下のdepthを0にする
            depth_resized[conf_resized <= 127] = 0
    
    # PNG形式で保存（16bit）
    depth_16bit = (depth_resized * 1000).astype(np.uint16)  # メートルをミリメートルに変換
    cv2.imwrite(tgt_path, depth_16bit)

def process_image_file(src_path, tgt_path):
    """
    imageファイルを処理して1024x768にdownscale
    """
    img = cv2.imread(src_path)
    if img is not None:
        # 1024x768にdownscale
        img_resized = cv2.resize(img, (1024, 768), interpolation=cv2.INTER_AREA)
        cv2.imwrite(tgt_path, img_resized)

def process_confidence_file(src_path, tgt_path):
    """
    confidenceファイルを処理して1024x768にupscale
    """
    conf = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
    if conf is not None:
        # 1024x768にupscale
        conf_resized = cv2.resize(conf, (1024, 768), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(tgt_path, conf_resized)

# 各データタイプのファイルを処理
data_types = ['depth', 'images', 'confidence']
extensions = ['.bin', '.jpg', '.png']

rgb_timestamps = []
depth_timestamps = []
rgb_paths = []
depth_paths = []

for data_type, ext in zip(data_types, extensions):
    print(f"Processing {data_type} files...")
    
    # ソースディレクトリ内の該当ファイルを検索
    pattern = os.path.join(src_dir, f"*{ext}")
    files = glob.glob(pattern)
    
    for src_file in files:
        # ファイル名を取得
        filename = os.path.basename(src_file)
        
        # タイムスタンプを変換
        timestamp_sec = convert_timestamp(filename)
        timestamp_sec_str = f"{timestamp_sec:.3f}"
        
        # 新しいファイル名を生成
        if data_type == 'depth':
            new_filename = f"{timestamp_sec_str}.png"
        elif data_type == 'images':
            new_filename = f"{timestamp_sec_str}.jpg"
        else:  # confidence
            new_filename = f"{timestamp_sec_str}.png"
        
        # ターゲットパス
        tgt_file = os.path.join(tgt_dir, data_type, new_filename)
        
        # ファイルを処理
        try:
            if data_type == 'depth':
                # 対応するconfidenceファイルのパスを生成
                conf_filename = filename.replace('.bin', '.png')
                conf_path = os.path.join(src_dir, conf_filename)
                process_depth_file(src_file, tgt_file, conf_path)
                depth_timestamps.append(timestamp_sec_str)
                depth_paths.append(tgt_file)
            elif data_type == 'images':
                process_image_file(src_file, tgt_file)
                rgb_timestamps.append(timestamp_sec_str)
                rgb_paths.append(tgt_file)
            else:  # confidence
                process_confidence_file(src_file, tgt_file)
                pass
            
            print(f"Processed: {filename} -> {new_filename}")
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")

print("Conversion completed!")


rgb_timestamps.sort()
depth_timestamps.sort()
rgb_paths.sort()
depth_paths.sort()

with open(os.path.join(tgt_dir,"associations.txt"), "w") as f:
    for rgb_timestamp, rgb_path, depth_timestamp, depth_path in zip(rgb_timestamps, rgb_paths, depth_timestamps, depth_paths):
        rgb_path = rgb_path.replace('/home/karino/', '')
        depth_path = depth_path.replace('/home/karino/', '')
        f.write(f"{rgb_timestamp} {rgb_path} {depth_timestamp} {depth_path}\n")
    print(f"wrote {os.path.join(tgt_dir, 'associations.txt')}")