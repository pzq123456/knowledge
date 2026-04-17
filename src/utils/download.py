# 文件下载工具

import os
import requests
from tqdm import tqdm
from urllib.parse import urlparse

def download_file(url, target_folder, global_bar):
    """
    支持断点续传的下载函数
    """
    filename = os.path.basename(urlparse(url).path) or "unknown_file"
    save_path = os.path.join(target_folder, filename)
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    try:
        # 1. 获取服务器文件总大小 (HEAD 请求)
        head_res = requests.head(url, headers=headers, timeout=10, allow_redirects=True)
        total_size = int(head_res.headers.get('content-length', 0))

        # 2. 检查本地进度
        initial_pos = 0
        if os.path.exists(save_path):
            initial_pos = os.path.getsize(save_path)
            if initial_pos >= total_size and total_size != 0:
                global_bar.write(f"[跳过] {filename} 已完整下载")
                return True

        # 3. 设置断点续传请求头
        if initial_pos > 0:
            headers['Range'] = f'bytes={initial_pos}-'

        # 4. 发起下载
        with requests.get(url, headers=headers, stream=True, timeout=30) as r:
            # 如果服务器不支持 Range (返回 200 而非 206)，则从头开始
            if r.status_code == 200:
                initial_pos = 0
                mode = 'wb'
            else:
                mode = 'ab'

            with open(save_path, mode) as f, tqdm(
                desc=filename[:20], # 截断长文件名保持界面整洁
                total=total_size,
                initial=initial_pos,
                unit='iB',
                unit_scale=True,
                unit_divisor=1024,
                leave=False
            ) as inner_bar:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        inner_bar.update(len(chunk))
        return True
    except Exception as e:
        global_bar.write(f"[错误] {filename}: {e}")
        return False

def main():
    csv_path = os.path.join("data", "文件路径.csv")
    target_dir = os.path.join("data", "tmp")

    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    if not os.path.exists(csv_path):
        print(f"找不到 CSV: {csv_path}")
        return

    with open(csv_path, 'r', encoding='utf-8') as f:
        urls = [line.strip() for line in f if line.strip()]

    # --- 全局进度条 ---
    with tqdm(total=len(urls), desc="总进度", unit="file") as global_bar:
        for url in urls:
            download_file(url, target_dir, global_bar)
            global_bar.update(1)

    print("\n所有任务处理完毕。")

if __name__ == "__main__":
    main()