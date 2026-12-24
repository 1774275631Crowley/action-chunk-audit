"""Fail closed before constructing another large model; never stop processes."""
import ctypes
import json
import os
import subprocess


def require_exclusive_model_run():
    command = "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    result = subprocess.run(['powershell', '-NoProfile', '-Command', command], capture_output=True,
                            text=True, encoding='utf-8', errors='replace', check=True)
    rows = json.loads(result.stdout or '[]')
    rows = rows if isinstance(rows, list) else [rows]
    markers = ['fit_native7_', 'check_native7_', 'serve_native7_']
    others = [row for row in rows if int(row['ProcessId']) != os.getpid()
              and any(mark in (row.get('CommandLine') or '') for mark in markers)]
    assert not others, 'Another Native7 model run is active; wait for its normal exit: ' + repr(others)
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                    ('total_phys', ctypes.c_ulonglong), ('avail_phys', ctypes.c_ulonglong),
                    ('total_commit', ctypes.c_ulonglong), ('avail_commit', ctypes.c_ulonglong),
                    ('total_virtual', ctypes.c_ulonglong), ('avail_virtual', ctypes.c_ulonglong),
                    ('avail_extended', ctypes.c_ulonglong)]
    memory = Memory()
    memory.length = ctypes.sizeof(Memory)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
    report = dict(available_ram_gib=memory.avail_phys / 2**30,
                  available_commit_gib=memory.avail_commit / 2**30,
                  other_native7_model_runs=0, unrelated_processes_untouched=True)
    assert report['available_ram_gib'] >= 20 and report['available_commit_gib'] >= 32, report
    print('EXCLUSIVE_MODEL_RESOURCE_GUARD', json.dumps(report), flush=True)
    return report
