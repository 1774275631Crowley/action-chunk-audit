"""Batch only frozen RGB; preserve original serial actor and validation."""
from native7_history_components import HistoryBank
from native7_cpu_prefetch import CpuInputReader,BoundedCpuPrefetch
from native7_frozen_visual_batch import encode_frozen_only,original_cpu_fields
class FrozenVisualPrefetchBank(HistoryBank):
    def __init__(self,policy,dataset_root,metadata,cpu_limit=128,gpu_limit=16):
        super().__init__(policy,dataset_root,metadata,cpu_limit,gpu_limit)
        self.dataset_root=dataset_root;self.pending=None
        self.train_count=sum(m['split']=='train' for m in metadata)
        assert all(m['split']=='train' for m in metadata[:self.train_count])
        self.encoded_groups=0;self.legacy_tail_groups=0;self.incompatible_groups=0
        self.queue_closed_records=[]
    def begin_train_update(self,indices):
        indices=list(indices);assert len(indices) in (6,8)
        assert indices==list(range(indices[0],indices[0]+len(indices)))
        assert all(self.metadata[i]['split']=='train' for i in indices)
        if self.pending is None:
            self.pending=BoundedCpuPrefetch(range(indices[0],self.train_count),lambda:CpuInputReader(self.dataset_root,self.metadata,'train','./workspace/T-Rex/ckpts/processor'))
        prepared=[self.pending.next() for _ in indices]
        assert [x.index for x in prepared]==indices
        if len(indices)==6:
            assert indices[-1]==self.train_count-1
            self.legacy_tail_groups+=1;self.end_epoch_inputs();return
        keys=('input_ids','attention_mask','pixel_values','image_grid_thw')
        if any(len({(tuple(x.batch[k].shape),x.batch[k].dtype) for x in prepared})!=1 for k in keys):
            self.incompatible_groups+=1;return # Original serial shape path; no padding/algorithm change.
        values=encode_frozen_only(self.model,prepared)
        for i,item,value in zip(indices,prepared,values):
            self.cpu[i]={**original_cpu_fields(self.policy,item.sample,self.metadata[i]),**value}
            self.gpu.pop(i,None);self.cpu.move_to_end(i)
            while len(self.cpu)>self.cpu_limit:self.cpu.popitem(last=False)
        self.encoded_groups+=1
    def end_epoch_inputs(self):
        if self.pending is not None:
            self.queue_closed_records.append(self.pending.counters())
            self.pending.close();self.pending=None
    def counters(self):
        value=super().counters()
        value.update(frozen_RGB_batch=8,actor_microbatch=1,encoded_groups=self.encoded_groups,legacy_tail_groups=self.legacy_tail_groups,incompatible_groups=self.incompatible_groups,
            CPU_prefetch=self.pending.counters() if self.pending else None)
        return value
