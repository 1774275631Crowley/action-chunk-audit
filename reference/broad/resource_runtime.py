from pathlib import Path
import ctypes,datetime,json,os,shutil,subprocess
D=Path(__file__).resolve().parent
P=D.parent

def report(plan=None,starting=False):
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ['total_phys','avail_phys','total_commit','avail_commit','total_virtual','avail_virtual','avail_extended']]
    m=Memory();m.length=ctypes.sizeof(Memory);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    state=dict(at=datetime.datetime.now().isoformat(),RAM=m.avail_phys/2**30,commit=m.avail_commit/2**30,disk={v:shutil.disk_usage(v+':/').free/2**30 for v in ['C','D']})
    state['warnings']=[label for label,value,line in [('RAM',state['RAM'],12),('commit',state['commit'],16),('C_disk',state['disk']['C'],30),('D_disk',state['disk']['D'],30)] if value<line]
    state['historical_reserves_warning_only']=True
    # Capacity protects the actual next checkpoint write, not a fixed 30/40GiB reserve.
    parent=Path((plan or {}).get('parent_checkpoint',''))
    need=(2*parent.stat().st_size+64*2**20) if parent.is_file() else 256*2**20
    if starting:need=max(need,4*parent.stat().st_size+64*2**20) if parent.is_file() else need
    assert shutil.disk_usage('C:/').free>=need,'Insufficient capacity for the actual atomic checkpoint write'
    assert shutil.disk_usage('D:/').free>=16*2**20,'Insufficient capacity for required logs'
    path=D/('RESOURCE_MEASUREMENTS_'+str(os.getpid())+'.json');tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(path)
    return state

def require_start_model_run(plan):
    query="Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select ProcessId,CommandLine | ConvertTo-Json -Compress"
    # Startup/save/reload remains a synchronization barrier. Independent admitted
    # diagnostic workers can join after this primary model has initialized.
    q=subprocess.run(['powershell','-NoProfile','-Command',query],capture_output=True,text=True,check=True)
    rows=json.loads(q.stdout or '[]');rows=rows if isinstance(rows,list) else [rows]
    markers=['fit_native7_','check_native7_','serve_native7_','compare_release_','compare_native7_']
    others=[r for r in rows if r['ProcessId']!=os.getpid() and any(x in (r.get('CommandLine') or '') for x in markers)]
    assert not others,('Checkpoint startup barrier is occupied',others)
    return report(plan,starting=True)

def record_gpu_capacity(torch):
    free,total=torch.cuda.mem_get_info()
    (D/('GPU_CAPACITY_'+str(os.getpid())+'.json')).write_text(json.dumps(dict(free_bytes=free,total_bytes=total,old30GiB_threshold_warning_only=free<30*2**30)))
