import logging
from pathlib import Path
from typing import Generator, List, Optional, Union

logger = logging.getLogger(__name__)

def scan_files(
    target_dir: Union[str, Path], 
    extensions: Optional[List[str]] = None, 
    recursive: bool = True
) -> Generator[Path, None, None]:
    """
    扫描目标目录中的文件。

    :param target_dir: 目标目录路径
    :param extensions: 过滤后缀列表，例如 ['.py', '.txt']。不传则返回所有文件。
    :param recursive: 是否递归扫描子目录
    :yield: 符合条件的 pathlib.Path 对象

    ```
    示例输出：
        [43] ML_UTP48_管...
        [43] ML_UTP50_综...
        [43] ML_UTP61_大...
        [43] ML_UTP8_城市...
        INFO:__main__:总共找到 43 个文件
    ```
    """
    base_path = Path(target_dir)

    # 1. 健壮性检查：路径是否存在且为目录
    if not base_path.exists():
        logger.error(f"路径不存在: {target_dir}")
        return
    if not base_path.is_dir():
        logger.error(f"目标不是一个目录: {target_dir}")
        return

    # 2. 统一后缀格式
    if extensions:
        extensions = [ext.lower() if ext.startswith('.') else f".{ext.lower()}" for ext in extensions]

    # 3. 执行扫描
    search_pattern = "**/*" if recursive else "*"
    
    try:
        for path in base_path.glob(search_pattern):
            try:
                # 只处理文件并检查权限
                if path.is_file():
                    if not extensions or path.suffix.lower() in extensions:
                        yield path
            except (PermissionError, OSError) as e:
                # 针对单个文件的权限或系统错误进行捕获，不中断整体扫描
                logger.warning(f"无法访问文件 {path}: {e}")
                continue
                
    except Exception as e:
        logger.critical(f"扫描目录时发生严重错误: {e}")

# --- 使用示例 ---
if __name__ == "__main__":
    # 模拟工程调用
    logging.basicConfig(level=logging.INFO)
    
    my_dir = "./data/tmp/doc"
    
    for file_path in scan_files(my_dir):
        # 配合 pathlib 的优势，可以直接获取文件名、绝对路径等
        print(f"[{sum(1 for _ in scan_files(my_dir))}] {file_path.name[:10]}...")
    
    # 给出一个简单的统计信息
    total_files = sum(1 for _ in scan_files(my_dir))
    logger.info(f"总共找到 {total_files} 个文件")