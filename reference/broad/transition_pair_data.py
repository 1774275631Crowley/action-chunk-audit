from pathlib import Path
import json
def load_metadata(plan):
 rows=json.loads(Path(plan['sampling_manifest']).read_text(encoding='utf-8'))
 assert len(rows)==512*32 and all(x['split']=='train' for x in rows)
 return rows
def evaluation_groups(ids):
 # Preserve the parent's original429 prediction batching/noise exactly.
 for begin,end in [(0,429),(429,len(ids))]:
  for offset in range(begin,end,8):yield offset,ids[offset:min(offset+8,end)]
