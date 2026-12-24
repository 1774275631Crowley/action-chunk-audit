"""Bounded retries for transient Windows sharing denial only; physics stays paused."""
from pathlib import Path
import json,os,time
STATS={'permission_retries':0,'exhausted_operations':0}

def permission_retry(call,attempts=20,delay=.05):
    assert 1<=attempts<=40 and 0<=delay<=.25
    for attempt in range(attempts):
        try:return call()
        except PermissionError:
            if attempt==attempts-1:
                STATS['exhausted_operations']+=1;raise
            STATS['permission_retries']+=1;time.sleep(delay)

def load_npz(path,allow_pickle=False):
    import numpy as np
    assert allow_pickle is False
    return permission_retry(lambda:np.load(path,allow_pickle=False))

def read_json(path):return json.loads(permission_retry(lambda:Path(path).read_text(encoding='utf-8-sig')))
def replace_file(source,target):return permission_retry(lambda:Path(source).replace(target))
def write_json(path,value):
    path=Path(path);temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    encoded=json.dumps(value,ensure_ascii=False,indent=2)
    permission_retry(lambda:temp.write_text(encoded,encoding='utf-8'))
    replace_file(temp,path)
