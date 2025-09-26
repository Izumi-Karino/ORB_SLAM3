"""
次のファイル構造を作る
rgb/timestamp.jpg
depth/timestamp.png
その構造でassociations.txtを作成する
associations.txtは次のようなフォーマット
timestamp rgb_path timestamp depth_path
timestampは秒.小数点以下6桁まで
"""

import glob
import os
import shutil
base_source_dir = "/home/karino/polish-pipeline/sfm_project/run_script_output/nextInovYuttiiPhone/iphone_12fps"
base_target_dir = "/home/karino/datasets/rgbd/OrbSLAM3nextInoviPhone"

os.makedirs(base_target_dir, exist_ok=True)

rgb_path = "images"
depth_path = "depth"
# depth_path = "upsampled_depth"

rgb_files = glob.glob(os.path.join(base_source_dir, rgb_path, "*.jpg"))
depth_files = glob.glob(os.path.join(base_source_dir, depth_path, "*.png"))

rgb_files.sort()
depth_files.sort()
microsecond = 1000000

min_time = int(os.path.basename(rgb_files[0]).split(".")[0]) / microsecond
os.makedirs(os.path.join(base_target_dir, "associations"), exist_ok=True)
with open(os.path.join(base_target_dir, "associations","associations.txt"), "w") as f:
    for rgb_file, depth_file in zip(rgb_files, depth_files):

        rgb_timestamp = int(os.path.basename(rgb_file).split(".")[0]) / microsecond - min_time
        depth_timestamp = int(os.path.basename(depth_file).split(".")[0]) / microsecond - min_time

        # ex: 1305031453.359684
        rgb_int_part = int(rgb_timestamp)
        rgb_frac_part = rgb_timestamp - rgb_int_part
        rgb_timestamp_str = f"{rgb_int_part:010d}{f"{rgb_frac_part:.6f}"[1:]}"# 10桁+小数点+6桁
        tgt_rgb_relative_path = os.path.join("rgb", f"{rgb_timestamp_str}.jpg")

        depth_int_part = int(depth_timestamp)
        depth_frac_part = depth_timestamp - depth_int_part
        depth_timestamp_str = f"{depth_int_part:010d}{f"{depth_frac_part:.6f}"[1:]}"
        tgt_depth_relative_path = os.path.join("depth", f"{depth_timestamp_str}.png")

        f.write(f"{rgb_timestamp} {tgt_rgb_relative_path} {depth_timestamp} {tgt_depth_relative_path}\n")

        # copy files
        os.makedirs(os.path.join(base_target_dir, "rgb"), exist_ok=True)
        os.makedirs(os.path.join(base_target_dir, "depth"), exist_ok=True)
        shutil.copy(rgb_file, os.path.join(base_target_dir, tgt_rgb_relative_path))
        shutil.copy(depth_file, os.path.join(base_target_dir, tgt_depth_relative_path))


