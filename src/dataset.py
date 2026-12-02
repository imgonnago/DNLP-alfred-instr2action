import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

def build_src(steps, sep_id, max_src_len):
        src_ids = []
        for sent in steps:
            src_ids += sent + [sep_id]
        src = src_ids[:max_src_len]
        return src

def collate(batch):
    src, tgt_in, tgt_out = zip(*batch)

    src = pad_sequence(src, batch_first=True, padding_value=0)
    tgt_in = pad_sequence(tgt_in, batch_first=True, padding_value=0)
    tgt_out = pad_sequence(tgt_out, batch_first=True, padding_value=0)
    return src, tgt_in, tgt_out

def chunk_targets(tgt_out, k, pad_id=0):
     Lt = tgt_out.size(1)
     padded = F.pad(tgt_out, (0, k - 1), value=pad_id)
     return torch.stack([padded[:, j:j + Lt] for j in range(k)], dim=-1)
     
class ActionDataset(Dataset):
    def __init__(
            self, 
            data,
            sep_id,
            bos_id,
            eos_id,
            max_src_len 
            ):
        self.items = []
        for actions, steps in data:
             src = torch.tensor(build_src(steps, sep_id, max_src_len))
             tgt_in = torch.tensor([bos_id] + actions)
             tgt_out = torch.tensor(actions + [eos_id])
             self.items.append((src, tgt_in, tgt_out))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
         return self.items[index]
