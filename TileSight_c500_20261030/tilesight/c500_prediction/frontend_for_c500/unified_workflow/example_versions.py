"""Preserve prior canonical example inode/attributes before atomic new export."""
from pathlib import Path
import os,hashlib,tempfile

def install(example,history,source):
    example=Path(example);history=Path(history);content=source.encode();new=hashlib.sha256(content).hexdigest()
    if example.exists() and example.read_bytes()==content:return None
    old=None
    if example.exists():
        before=example.stat();digest=hashlib.sha256(example.read_bytes()).hexdigest();target=history/(example.stem+'.'+digest+'.py');target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if target.stat().st_ino!=before.st_ino or target.stat().st_dev!=before.st_dev:raise ValueError('example history exists with different inode; explicit reconciliation required')
        else:os.link(example,target)
        old={'old_sha256':digest,'preserved_path':str(target),'old_stat':{'inode':before.st_ino,'device':before.st_dev,'mode':before.st_mode,'mtime_ns':before.st_mtime_ns,'size':before.st_size},'new_sha256':new,'reason':'authorized new successful export; prior canonical bytes/inode/mode/mtime retained by history hardlink, atomic new canonical file'}
    example.parent.mkdir(parents=True,exist_ok=True)
    fd,path=tempfile.mkstemp(prefix='.'+example.name+'.',dir=example.parent)
    try:
        with os.fdopen(fd,'wb') as stream:stream.write(content)
        os.chmod(path,0o644);os.replace(path,example)
    finally:
        if Path(path).exists():Path(path).unlink()
    return old
