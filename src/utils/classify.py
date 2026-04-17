'''
# 文件分类工具
这个工具会扫描指定文件夹中的所有文件，统计它们的后缀名及其数量，并根据后缀名将文件移动到对应的子文件夹中。
'''
import os
import shutil
from collections import Counter

def scan_files(target_dir):
    """
    扫描文件夹，统计后缀名及其数量
    """
    if not os.path.exists(target_dir):
        print(f"错误: 目标文件夹 '{target_dir}' 不存在。")
        return None

    # 统计所有后缀
    extensions = []
    files_to_process = []
    
    for filename in os.listdir(target_dir):
        path = os.path.join(target_dir, filename)
        
        # 只处理文件，忽略文件夹
        if os.path.isfile(path):
            # 获取后缀并转为小写（例如 .PDF -> .pdf）
            ext = os.path.splitext(filename)[1].lower()
            if not ext:
                ext = ".no_extension"
            
            extensions.append(ext)
            files_to_process.append((filename, ext))
    
    stats = Counter(extensions)
    
    print("--- 扫描报告 ---")
    print(f"总文件数: {len(files_to_process)}")
    print("发现的后缀及其数量:")
    for ext, count in stats.items():
        print(f"  {ext}: {count}")
    print("----------------")
    
    return files_to_process

def organize_files(target_dir, file_list):
    """
    执行整理逻辑：将文件移动到对应的后缀文件夹
    """
    print("\n开始整理文件...")
    for filename, ext in file_list:
        # 去掉点号作为文件夹名，例如 .pdf -> pdf
        folder_name = ext.replace('.', '') if ext != ".no_extension" else "others"
        
        # 创建子文件夹路径 (例如 data/tmp/pdf)
        sub_folder = os.path.join(target_dir, folder_name)
        if not os.path.exists(sub_folder):
            os.makedirs(sub_folder)
            
        # 移动文件
        src_path = os.path.join(target_dir, filename)
        dest_path = os.path.join(sub_folder, filename)
        
        try:
            shutil.move(src_path, dest_path)
        except Exception as e:
            print(f"无法移动 {filename}: {e}")

    print("整理完成！")

def main():
    # 设置下载文件所在的目录
    target_dir = os.path.join("data", "tmp")
    
    # 1. 扫描并输出
    file_list = scan_files(target_dir)
    
    # 2. 确认是否继续
    if file_list:
        confirm = input("\n是否根据上述后缀开始移动文件？(y/n): ").lower()
        if confirm == 'y':
            organize_files(target_dir, file_list)
        else:
            print("操作已取消。")

if __name__ == "__main__":
    main()