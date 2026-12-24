"""End CPU lookahead at finite update boundaries; all tensor computation inherited."""
from native7_cpu_prefetch import BoundedCpuPrefetch,CpuInputReader
from history_factor_bank import HistoryFactorBank

def segment_end(start,boundaries,total):
    assert 0<=start<total
    return min([v for v in boundaries if v>start]+[total])

class SegmentedHistoryBank(HistoryFactorBank):
    def __init__(self,*args,segment_updates,**kwargs):
        super().__init__(*args,**kwargs)
        self.segment_boundaries=tuple(sorted(set(32*x for x in segment_updates)))
        assert self.segment_boundaries[-1]==self.train_count
        self.current_segment_end=None
    def begin_train_update(self,indices):
        indices=list(indices)
        if self.pending is None:
            self.current_segment_end=segment_end(indices[0],self.segment_boundaries,self.train_count)
            assert indices[-1]<self.current_segment_end
            self.pending=BoundedCpuPrefetch(range(indices[0],self.current_segment_end),lambda:CpuInputReader(self.dataset_root,self.metadata,'train','./workspace/T-Rex/ckpts/processor'))
        assert indices[-1]<self.current_segment_end
        super().begin_train_update(indices)
        if indices[-1]+1==self.current_segment_end:
            # Last requested input has been consumed; no speculative next-segment reader call.
            self.end_epoch_inputs()
