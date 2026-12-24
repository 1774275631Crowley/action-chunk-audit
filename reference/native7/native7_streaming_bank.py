"""Bounded on-demand current-image features over frozen full-data anchors."""
import collections
from native7_feature_bank import FeatureBank
from native7_state_dataset import Native7StateIndex


class StreamingFeatureBank(FeatureBank):
    def __init__(self,policy,dataset_root,metadata,cpu_limit=128,gpu_limit=16):
        super().__init__(policy,limit=gpu_limit)
        self.cpu=collections.OrderedDict();self.cpu_limit=cpu_limit;self.metadata=metadata
        self.indexes={s:Native7StateIndex(dataset_root,s) for s in ['train','validation']}
        self.lookup={s:{r['episode_id']:i for i,r in enumerate(x.base.rows)} for s,x in self.indexes.items()}
        self.features_encoded=0;self.cpu_hits=0;self.gpu_hits=0

    def get(self,index):
        if index in self.gpu:
            self.gpu_hits+=1;self.gpu.move_to_end(index);return self.gpu[index]
        if index not in self.cpu:
            meta=self.metadata[index];dataset=self.indexes[meta['split']]
            row=self.lookup[meta['split']][meta['episode_id']]
            sample=dataset[(dataset.base.ends[row-1] if row else 0)+meta['frame']]
            # FeatureBank.add creates exactly one detached CPU feature; discard its
            # temporary list immediately instead of retaining the full corpus.
            cache=self.cpu;self.cpu=[]
            try:
                super().add(sample,meta);value=self.cpu[0]
            finally:
                self.cpu=cache
            self.cpu[index]=value;self.features_encoded+=1
            if len(self.cpu)>self.cpu_limit:self.cpu.popitem(last=False)
        else:self.cpu_hits+=1
        self.cpu.move_to_end(index)
        return super().get(index)

    def counters(self):
        return dict(cpu_entries=len(self.cpu),gpu_entries=len(self.gpu),features_encoded=self.features_encoded,
                    cpu_hits=self.cpu_hits,gpu_hits=self.gpu_hits,cpu_limit=self.cpu_limit,gpu_limit=self.limit)
