import os

class FileUtil(object):
    @staticmethod
    def set_prefix(filepath: str, prefix: str):
        dirname = os.path.dirname(filepath)
        basename = os.path.basename(filepath)
        return os.path.join(dirname, f"{prefix}{basename}")
