from __future__ import absolute_import
from __future__ import print_function
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
import sys; sys.path.append('..')
from torch.optim.lr_scheduler import ReduceLROnPlateau
from datetime import datetime, timedelta
import time

import numpy as np
from sklearn import metrics
import matplotlib.pyplot as plt
import torch
import matplotlib.pyplot as plt
from .utils import get_model_performance
import os

class Trainer():
    def __init__(self, args):
        self.args = args
        self.time_start = time.time()
        self.time_end = time.time()
        self.start_epoch = 1
        self.patience = 0
        # Names the phenotype columns in metric warnings, so an undefined AUROC
        # can be traced to a condition rather than a bare index. Populated by
        # set_class_names() once the dataloaders exist; falls back to indices.
        self.class_names = None
        self.levels = np.array(['acute', 'acute' ,'acute' ,'mixed' ,'chronic' ,'chronic', 'acute', 'mixed', 'mixed' ,'chronic', 'mixed' ,'chronic', 
        'chronic' ,'chronic' ,'acute', 'acute', 'chronic' ,'mixed', 'acute' ,
        'acute', 'acute' ,'acute' ,'acute', 'acute' ,'acute'])

    def set_class_names(self, dl):
        """Best-effort lookup of the phenotype column names from a dataloader.

        Purely cosmetic -- it only makes metric warnings readable. Any failure
        leaves class_names as None and the metrics fall back to 'class 0', etc.
        """
        try:
            ds = dl.dataset
            names = getattr(ds, 'CLASSES', None)
            if names is None:
                names = getattr(getattr(ds, 'ehr_ds', None), 'CLASSES', None)
            if names:
                self.class_names = list(names)
        except Exception:
            pass

    def train(self):
        pass

    def train_epoch(self):
        pass

    def validate(self):
        pass

    def load_ehr_pheno(self, load_state):
        
        checkpoint = torch.load(load_state)
        own_state = self.model.state_dict()

        for name, param in checkpoint['state_dict'].items():
            if name not in own_state or 'ehr_model' not in name:
                # print(name)
                continue
            if isinstance(param, torch.nn.Parameter):
                param = param.data
            own_state[name].copy_(param)

        print(f'loaded ehr checkpoint from {load_state}')

    def load_state(self, state_path=None):
        if state_path is None:
            return
        # map_location: a checkpoint saved on a GPU (Colab/cluster) failed to load
        # on a CPU-only machine. On the device it was saved from, this is the
        # same as before. Trainers without a `device` keep torch's default.
        checkpoint = torch.load(state_path, map_location=getattr(self, 'device', None))


        own_state = self.model.state_dict()
        
        checkpoint_state = checkpoint['state_dict']

        not_loaded = []
        not_found = list(own_state.keys())  # Start by assuming all model keys are missing

        # for name, param in checkpoint['state_dict'].items():
        #     if name not in own_state:
        #         # print(name)
        #         continue
        #     if isinstance(param, torch.nn.Parameter):
        #         param = param.data
        #     own_state[name].copy_(param)
        # print(f'loaded model checkpoint from {state_path}')
        
        for name, param in checkpoint_state.items():
            if name not in own_state:
                not_loaded.append(name)  # Found in checkpoint but not in model
                continue
            if isinstance(param, torch.nn.Parameter):
                param = param.data
            own_state[name].copy_(param)
            not_found.remove(name)  # Successfully loaded, so remove from missing list
        
        # F3: the head chosen on validation at the best epoch (c-msma / c-e-msma).
        if 'best_head' in checkpoint:
            self.best_head = checkpoint['best_head']

        # Load weights for 'c-msma' fusion type
        if self.args.fusion_type == 'c-msma' and 'weights' in checkpoint:
            self.weights = nn.Parameter(checkpoint['weights'].to(self.device))
            print("Loaded weights for c-msma")

        print(f'Loaded model checkpoint from {state_path}')
        if not_loaded:
            print(f'Not Loaded (found in checkpoint, but not in model): {not_loaded}')
        if not_found:
            print(f'Not Found (expected in checkpoint, but missing): {not_found}')
        

    def load_cxr_pheno(self, load_state):
        checkpoint = torch.load(load_state)

        own_state = self.model.state_dict()

        for name, param in checkpoint['state_dict'].items():
            if name not in own_state or 'cxr_model' not in name:
                # print(name)
                continue
            if isinstance(param, torch.nn.Parameter):
                param = param.data
            own_state[name].copy_(param)

        print(f'loaded cxr checkpoint from {load_state}')
        
    #: F2 -- the state_dict keys each Round 2b parent supplies to Round 3 (prefixes).
    READER_KEYS = {
        'ehr': ('ehr_model.', 'fusion_model.ehr_model.', 'fusion_model.ehr_classifier.',
                'fusion_model.ehr_confidence_predictor.', 'fusion_model.ehr_temperature'),
        'cxr': ('cxr_model.', 'fusion_model.cxr_model.', 'fusion_model.cxr_classifier.',
                'fusion_model.cxr_confidence_predictor.', 'fusion_model.cxr_temperature'),
        'rr': ('text_model.fc_rr.', 'text_model.bert.', 'fusion_model.text_model.fc_rr.',
               'fusion_model.text_model.bert.', 'fusion_model.rr_'),
        'dn': ('text_model.fc_dn.', 'text_model.bert.', 'fusion_model.text_model.fc_dn.',
               'fusion_model.text_model.bert.', 'fusion_model.dn_'),
    }
    #: Round 3 modules no parent has: trained from scratch (or set by equalize()).
    ROUND3_NEW = ('_high_proj.', '_low_proj.')

    @classmethod
    def reader_key(cls, key, reader):
        return key.startswith(cls.READER_KEYS[reader]) and not any(
            n in key for n in cls.ROUND3_NEW)

    def load_reader_parents(self, args):
        """F2: load each Round 2b parent into Round 3 with only its own reader's keys.

        load_state() copies every key whose name matches, in the order ehr, cxr,
        rr, dn, and Tensor.copy_ broadcasts. Round 3 is the first run that loads
        several files into one model (whose encoders are registered at top level
        and inside fusion_model, and whose *_fixed copies are the same modules),
        so a parent carrying another reader's weights would silently overwrite
        that reader. Here each parent supplies only READER_KEYS[reader]: every
        such model key must be in the file with the same shape and vice versa,
        rr and dn must carry identical BERT weights, and after all parents are
        in, every reader tensor of the model (aliases included) must be
        bit-identical to its parent file. Anything else raises.
        See docs/model_track_notes.md, "Round 3: F2".
        """
        if args.task == 'pneumonia-48h' and (args.load_dn or 'DN' in args.modalities):
            raise SystemExit('[F2] discharge notes (DN) are outside the first 48-hour prediction window and are not used for pneumonia-48h.')
        if args.task == 'in-hospital-mortality' and (args.load_dn or 'DN' in args.modalities):
            raise SystemExit('[F2] discharge notes (DN) are never used for in-hospital '
                             'mortality: they leak the outcome.')
        own = self.model.state_dict()
        loaded = {}
        for reader in ('ehr', 'cxr', 'rr', 'dn'):
            path = getattr(args, f'load_{reader}')
            if not path:
                if reader.upper() in args.modalities.split('-'):
                    print(f'[F2] WARNING no --load_{reader}: the {reader} reader keeps its '
                          'initial weights')
                continue
            checkpoint = torch.load(path, map_location=getattr(self, 'device', None))
            state = checkpoint['state_dict']
            mine = {k: v for k, v in state.items() if self.reader_key(k, reader)}
            wanted = {k for k in own if self.reader_key(k, reader)}
            ignored = {}
            for k in state:
                if k not in mine:
                    ignored[k.split('.')[0]] = ignored.get(k.split('.')[0], 0) + 1
            problems = [f'missing in the file: {k}' for k in sorted(wanted - set(mine))]
            problems += [f'not in the model: {k}' for k in sorted(set(mine) - wanted)]
            problems += [f'shape {tuple(v.shape)} in the file, {tuple(own[k].shape)} in the '
                         f'model: {k}' for k, v in mine.items()
                         if k in own and tuple(v.shape) != tuple(own[k].shape)]
            if problems:
                raise SystemExit(f'[F2] {reader} parent {path} does not fit Round 3 '
                                 f'({len(problems)}):\n  ' + '\n  '.join(problems[:20]))
            for other in ('rr', 'dn'):
                if reader in ('rr', 'dn') and other in loaded and other != reader:
                    bert = [k for k in mine if '.bert.' in f'.{k}']
                    differ = [k for k in bert
                              if not torch.equal(mine[k], loaded[other][1][k])]
                    if differ:
                        raise SystemExit(f'[F2] BERT weights differ between the {other} and '
                                         f'{reader} parents ({len(differ)} tensors, e.g. '
                                         f'{differ[0]}); both must be the same frozen BERT.')
            with torch.no_grad():
                for k, v in mine.items():
                    own[k].copy_(v)  # same shape (checked): no broadcasting
            loaded[reader] = (path, mine)
            print(f'[F2] {reader}: {len(mine)} keys from {path}; ignored other keys in the '
                  f'file: {ignored or "none"}')

        own = self.model.state_dict()
        for reader, (path, mine) in loaded.items():
            checked = 0
            for k, tensor in own.items():
                source = k.replace('_model_fixed.', '_model.')  # same modules, second name
                if not self.reader_key(source, reader):
                    continue
                if source not in mine or not torch.equal(tensor, mine[source].to(tensor.device)):
                    raise SystemExit(f'[F2] {reader}: {k} is not bit-identical to {path} '
                                     f'after loading every parent.')
                checked += 1
            print(f'{reader}: {checked} tensors bit-identical to {path}')

    def load_model(self, args):
        if args.pretrained_model:
            self.load_state(state_path=args.pretrained_model)
            print('pretrained fusion architecture loaded')
        if args.fusion_type in ('c-msma', 'c-e-msma'):
            # F2: Round 3 loads its four parents strictly, one reader each.
            self.load_reader_parents(args)
            return
        if args.load_ehr:
            self.load_state(state_path=args.load_ehr)
            print("ehr loaded")
        if args.load_cxr:
            self.load_state(state_path=args.load_cxr)
            print("cxr loaded")
        if args.load_rr:
            self.load_state(state_path=args.load_rr)
            print("rr loaded")
        if args.load_dn:
            self.load_state(state_path=args.load_dn)
            print("dn loaded")  
        

    def freeze(self, model):
        for p in model.parameters():
           p.requires_grad = False
    def plot_array(self, array, disc='loss'):
        plt.plot(array)
        plt.ylabel(disc)
        plt.savefig(f'{disc}.pdf')
        plt.close()
        
    def computeAUROC(self, y_true, predictions, verbose=1):

        predictions = np.array(predictions)

        # Five aggregate sklearn calls used to sit here (roc_auc_score with
        # average=None/micro/macro/weighted, plus average_precision_score).
        # Every result was discarded two lines later, where auc_scores and
        # auprc_scores are reassigned to empty lists. They were pure dead
        # computation, and the main source of the UndefinedMetricWarning wall on
        # any batch containing a phenotype with no positives. Removed.

        auc_scores = []
        auprc_scores = []
        ci_auroc = []
        ci_auprc = []
        if len(y_true.shape) == 1:
            y_true = y_true[:, None]
            predictions = predictions[:, None]
        # for i in range(y_true.shape[1]):
        #         unique_classes, counts = np.unique(y_true[:, i], return_counts=True)
        #         print(f'y_true column {i} unique classes: {unique_classes} with counts: {counts}')
        for i in range(y_true.shape[1]):
            df = pd.DataFrame({'y_truth': y_true[:, i], 'y_pred': predictions[:, i]})
            label = self.class_names[i] if getattr(self, 'class_names', None) \
                and i < len(self.class_names) else f'class {i}'
            (test_auprc, upper_auprc, lower_auprc), (test_auroc, upper_auroc, lower_auroc) = \
                get_model_performance(df, label=label,
                                      num_iter=getattr(self.args, 'bootstrap_iters', 1000))
            auc_scores.append(test_auroc)
            auprc_scores.append(test_auprc)
            ci_auroc.append((lower_auroc, upper_auroc))
            ci_auprc.append((lower_auprc, upper_auprc))

        auc_scores = np.array(auc_scores, dtype=float)
        auprc_scores = np.array(auprc_scores, dtype=float)

        # np.mean propagates NaN, so one phenotype with zero positives turned
        # auroc_mean into nan for all classes. That poisoned model selection --
        # `if self.best_auroc < ret['auroc_mean']` is False for nan, so no
        # checkpoint was ever saved and patience incremented every epoch, giving
        # a silent early stop with nothing written. nanmean averages the
        # computable classes instead; n_classes_scored records how many
        # contributed so a partial mean can never be mistaken for the full one.
        n_scored = int(np.sum(~np.isnan(auc_scores)))
        n_total = int(auc_scores.size)

        if n_scored == 0:
            auroc_mean = float('nan')
            auprc_mean = float('nan')
        else:
            auroc_mean = float(np.nanmean(auc_scores))
            auprc_mean = float(np.nanmean(auprc_scores))

        suffix = '' if n_scored == n_total else '  <-- PARTIAL, see [metrics] lines above'
        print(f"  [metrics] auroc_mean {auroc_mean:.4f} over "
              f"{n_scored}/{n_total} classes{suffix}")

        return { "auc_scores": auc_scores,

            "auroc_mean": auroc_mean,
            "auprc_mean": auprc_mean,
            "auprc_scores": auprc_scores,
            'ci_auroc': ci_auroc,
            'ci_auprc': ci_auprc,
            'n_classes_scored': n_scored,
            'n_classes_total': n_total,
            }
            
    def compute_unimodal_AUROC(self, y_true, predictions, ages, genders, ethnicities, prefix='', verbose=1):
        
        def group_metrics(y_true, predictions, group_values, group_name, prefix=''):
            group_aucs = {}
            group_auprcs = {}
            for value in np.unique(group_values):
                idx = np.where(group_values == value)[0]
                if len(idx) > 0:
                    if len(np.unique(y_true[idx])) > 1:  # Ensure there are at least two classes
                        group_auc = metrics.roc_auc_score(y_true[idx], predictions[idx], average="macro")
                        group_auprc = metrics.average_precision_score(y_true[idx], predictions[idx], average="macro")
                        group_aucs[f'{prefix}{group_name}_{value}_auroc'] = group_auc
                        group_auprcs[f'{prefix}{group_name}_{value}_auprc'] = group_auprc
                    else:
                        group_aucs[f'{prefix}{group_name}_{value}_auroc'] = None
                        group_auprcs[f'{prefix}{group_name}_{value}_auprc'] = None
            return group_aucs, group_auprcs
            
        predictions = np.array(predictions)
        
        auc_scores = metrics.roc_auc_score(y_true, predictions, average=None)
        ave_auc_micro = metrics.roc_auc_score(y_true, predictions, average="micro")
        ave_auc_macro = metrics.roc_auc_score(y_true, predictions, average="macro")
        ave_auc_weighted = metrics.roc_auc_score(y_true, predictions, average="weighted")
        auprc = metrics.average_precision_score(y_true, predictions, average=None)
    
        # Overall AUROC and AUPRC scores
        auc_scores = []
        auprc_scores = []
        ci_auroc = []
        ci_auprc = []
        if len(y_true.shape) == 1:
            y_true = y_true[:, None]
            predictions = predictions[:, None]
    
        for i in range(y_true.shape[1]):
            df = pd.DataFrame({'y_truth': y_true[:, i], 'y_pred': predictions[:, i]})
            (test_auprc, upper_auprc, lower_auprc), (test_auroc, upper_auroc, lower_auroc) = get_model_performance(df)
            auc_scores.append(test_auroc)
            auprc_scores.append(test_auprc)
            ci_auroc.append((lower_auroc, upper_auroc))
            ci_auprc.append((lower_auprc, upper_auprc))
    
        auc_scores = np.array(auc_scores)
        auprc_scores = np.array(auprc_scores)
        
        # Calculate AUROC and AUPRC for different demographic groups
        age_aucs, age_auprcs = group_metrics(y_true, predictions, np.array(ages), 'age', prefix)
        gender_aucs, gender_auprcs = group_metrics(y_true, predictions, np.array(genders), 'gender', prefix)
        ethnicity_aucs, ethnicity_auprcs = group_metrics(y_true, predictions, np.array(ethnicities), 'ethnicity', prefix)
    
        return {
            "auc_scores": auc_scores,
            "auroc_mean": np.mean(auc_scores),
            "auprc_mean": np.mean(auprc_scores),
            "auprc_scores": auprc_scores, 
            'ci_auroc': ci_auroc,
            'ci_auprc': ci_auprc,
            "age_aucs": age_aucs,
            "gender_aucs": gender_aucs,
            "ethnicity_aucs": ethnicity_aucs,
            "age_auprcs": age_auprcs,
            "gender_auprcs": gender_auprcs,
            "ethnicity_auprcs": ethnicity_auprcs
        }


    def step_lr(self, epoch):
        step = self.steps[0]
        for index, s in enumerate(self.steps):
            if epoch < s:
                break
            else:
                step = s

        lr = self.args.lr * (0.1 ** (epoch // step))
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def get_eta(self, epoch, iter):
        # import pdb; pdb.set_trace()
        done_epoch = epoch - self.start_epoch
        remaining_epochs = self.args.epochs - epoch

        iter +=1
        self.time_end = time.time()
        
        delta = self.time_end - self.time_start
        
        done_iters = len(self.train_dl) * done_epoch + iter
        
        remaining_iters = len(self.train_dl) * remaining_epochs - iter

        delta = (delta/done_iters)*remaining_iters
        
        sec = timedelta(seconds=int(delta))
        d = (datetime(1,1,1) + sec)
        eta = f"{d.day-1} Days {d.hour}:{d.minute}:{d.second}"

        return eta
    #: Steps between progress lines in a training pass (plus one at step 0).
    PROGRESS_EVERY = 200

    def progress(self, phase, done, total):
        """Print 'progress HH:MM:SS epoch E <phase> step done/total' at step 0 and every 200.

        A Round 2 epoch of a note reader takes over an hour on an L4 and used to
        print nothing between 'starting train epoch' and the next validation,
        which looked like a hang. Output only; no effect on training.
        """
        if done % self.PROGRESS_EVERY == 0:
            stamp = time.strftime('%H:%M:%S')
            print(f'progress {stamp} epoch {self.epoch} {phase} step {done}/{total}', flush=True)

    def keep_frozen_readers_in_eval(self):
        """With --frozen_readers_eval, put every fully frozen subtree in eval mode.

        Call right after self.model.train(). That call puts the whole model in
        train mode, including the frozen reader, so BERT's dropout (p=0.1) was
        active while Round 2 / 2b trained the head -- unlike how the reader was
        trained and evaluated. A subtree counts as frozen when it has parameters
        and none requires grad; trainable modules (the confidence head, the
        temperature) keep train mode.

        Only for c-unimodal_* / temp_c-unimodal_* (Round 2 / 2b); Round 3
        (c-msma, c-e-msma) is never touched. Returns the switched module names.
        """
        if not getattr(self.args, 'frozen_readers_eval', False):
            return []
        if 'c-unimodal' not in self.args.fusion_type:
            return []
        switched = []

        def visit(name, module):
            params = list(module.parameters())
            if params and not any(p.requires_grad for p in params):
                module.eval()
                switched.append(name)
                return
            for child_name, child in module.named_children():
                visit(f'{name}.{child_name}' if name else child_name, child)

        visit('', self.model)
        return switched

    def confidence_logits(self, output):
        """A c-unimodal output as [batch, tokens, classes], class axis dropped when 1.

        This used to be a bare `.squeeze()`, which also removed the token axis
        when there is one token -- the CXR confidence input by default is the
        CLS vector as a length-1 sequence ([B, 1, D] -> [B, 1, 25]), so the
        target was then repeated over the class axis and the loss failed on
        shape. Wherever the old squeeze worked (batch and tokens > 1) the result
        is identical. See docs/model_track_notes.md, "CXR confidence input".

        Lives on the base Trainer so MSMA_Trainer (Round 2) and calibration
        (Round 2b) share it without importing each other.

        Only a 3-D output has a class axis to drop. With num_classes 1
        (mortality) ConfidencePredictor has already squeezed it, so the output
        is [batch, tokens] -- and for the single default CXR token that is
        [B, 1], whose last axis is the *token* axis and must be kept. Phenotyping
        outputs are always 3-D [B, tokens, 25], so they are unaffected.
        """
        pred = output[self.args.fusion_type]
        return pred.squeeze(-1) if pred.dim() == 3 and pred.shape[-1] == 1 else pred

    def get_gt(self, y_ehr, y_cxr):
        if 'radiology' in self.args.labels_set :
            return y_cxr
        else:
            return torch.from_numpy(y_ehr).float()

    def checkpoint_path(self, prefix='best'):
        """Path for a checkpoint of the given kind.

        `prefix` used to be accepted but ignored -- the filename was always
        'best_checkpoint_...', so saving a 'last' checkpoint would silently
        overwrite the best one. It now selects the file.
        """
        save_dir = f'{self.args.save_dir}/{self.args.task}/{self.args.fusion_type}'
        return (f'{save_dir}/{prefix}_checkpoint_{self.args.lr}_{self.args.task}'
                f'_{self.args.fusion_type}_{self.args.modalities}_{self.args.data_pairs}.pth.tar')

    def save_checkpoint(self, prefix='best'):
        path = self.checkpoint_path(prefix)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        checkpoint_data = {
            'epoch': self.epoch,
            'state_dict': self.model.state_dict(),
            'best_auroc': self.best_auroc,
            'optimizer': self.optimizer.state_dict(),
            'patience': self.patience,
        }

        # Save weights only if fusion type is 'c-msma'
        if self.args.fusion_type == 'c-msma' or self.args.fusion_type == 'c-e-msma':
            checkpoint_data['weights'] = self.weights.detach().cpu()
            # F3: the head chosen on validation, so eval() reports it on test.
            if getattr(self, 'best_head', None):
                checkpoint_data['best_head'] = self.best_head

        # Write to a temp file and rename, rather than straight to `path`.
        # Training is handed between Colab accounts, and a session can be cut
        # off with no warning -- including mid-write. A 285 MB save to a Drive
        # mount takes seconds, so a direct write leaves a truncated file at the
        # real checkpoint name, which resume then tries to load first.
        #
        # os.replace is atomic on a normal filesystem. On Google Drive's FUSE
        # layer that guarantee is weaker, so this reduces the window rather
        # than closing it -- resume_from_checkpoint() also falls back to the
        # 'best' checkpoint if the file it picks turns out to be unreadable.
        tmp_path = f"{path}.tmp"
        torch.save(checkpoint_data, tmp_path)
        os.replace(tmp_path, path)
        print(f"saving {prefix} checkpoint at epoch {self.epoch} -> {path}")

    def resume_from_checkpoint(self):
        """Restore full training state so a killed run continues where it left off.

        load_state() deliberately restores weights only -- it is also used to
        warm-start from someone else's checkpoint, where carrying over the epoch
        counter and optimizer state would be wrong. This is the other case:
        continuing *our own* interrupted run.

        Prefers the per-epoch 'last' checkpoint, falling back to 'best'.
        Returns True if training state was restored.
        """
        candidates = [self.checkpoint_path('last'), self.checkpoint_path('best')]
        existing = [p for p in candidates if os.path.isfile(p)]

        if not existing:
            print(f"[resume] no checkpoint found in "
                  f"{os.path.dirname(candidates[0])} -- starting fresh from epoch 0")
            return False

        # Try each in turn. A checkpoint truncated by a session dying mid-write
        # raises here rather than loading silently wrong, so falling through to
        # the next candidate turns "the next person is stuck" into "the next
        # person continues from the last good state, loudly warned".
        checkpoint, path = None, None
        for candidate in existing:
            try:
                checkpoint = torch.load(candidate, map_location=self.device)
                path = candidate
                break
            except Exception as error:
                print(f"[resume] WARNING: could not read {candidate}")
                print(f"[resume]          {type(error).__name__}: {error}")
                print(f"[resume]          Most likely truncated by a session that "
                      f"died mid-save. Trying the next checkpoint.")

        if checkpoint is None:
            print("[resume] ERROR: every checkpoint present is unreadable. "
                  "Not starting fresh, because that would silently discard the "
                  "run -- delete or repair them and re-run deliberately.")
            raise RuntimeError(
                f"all checkpoints unreadable: {existing}")

        if path != candidates[0] and os.path.isfile(candidates[0]):
            print(f"[resume] NOTE: fell back to {os.path.basename(path)}. "
                  "Progress since the last *improving* epoch is lost.")

        own_state = self.model.state_dict()
        for name, param in checkpoint['state_dict'].items():
            if name not in own_state:
                continue
            if isinstance(param, torch.nn.Parameter):
                param = param.data
            own_state[name].copy_(param)

        if 'optimizer' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer'])
        if 'weights' in checkpoint and hasattr(self, 'weights'):
            self.weights = nn.Parameter(checkpoint['weights'].to(self.device))

        self.best_auroc = checkpoint.get('best_auroc', self.best_auroc)
        self.patience = checkpoint.get('patience', 0)
        self.start_epoch = checkpoint['epoch'] + 1

        print("=" * 62)
        print("[resume] RESUMING an interrupted run")
        print(f"[resume]   checkpoint   : {path}")
        print(f"[resume]   saved at epoch: {checkpoint['epoch']}")
        print(f"[resume]   starting from epoch: {self.start_epoch}")
        print(f"[resume]   restored best_auroc: {self.best_auroc}")
        print(f"[resume]   restored patience  : {self.patience}")
        print(f"[resume]   optimizer state restored: {'optimizer' in checkpoint}")
        print("=" * 62)
        return True

    # def plot_stats(self, key='loss', filename='training_stats.pdf'):
    #     for loss in self.epochs_stats:
    #         if key in loss:
    #             plt.plot(self.epochs_stats[loss], label = f"{loss}")
        
    #     plt.xlabel('epochs')
    #     plt.ylabel(key)
    #     plt.title(key)
    #     plt.legend()
    #     plt.savefig(f"{self.args.save_dir}/{filename}")
    #     plt.close()
    def print_and_write(self, ret, prefix='val', isbest=False, filename='results.txt'):

        #with open(f"{self.args.save_dir}/{filename}", 'a') as results_file:
        if isbest:
            
            ci_auroc_all = []
            ci_auprc_all = []
            
            print(f"Number of AUC scores: {len(ret['auc_scores'])}")
            
            if len(ret['auc_scores'].shape) > 0 and len(ret['auc_scores'])<=len(self.val_dl.dataset.CLASSES):
                
                for index, class_auc in enumerate(ret['auc_scores']):
                    # line = f'{self.val_dl.dataset.CLASSES[index]: <90} & {class_auc:0.3f} & {ret["auprc_scores"][index]:0.3f} ' 
                    line = f'{self.val_dl.dataset.CLASSES[index]: <90} & {class_auc:0.3f}({ret["ci_auroc"][index][1]:0.3f}, {ret["ci_auroc"][index][0]:0.3f}) & {ret["auprc_scores"][index]:0.3f} ({ret["ci_auprc"][index][1]:0.3f}, {ret["ci_auprc"][index][0]:0.3f}) ' 
                    ci_auroc_all.append([ret["ci_auroc"][index][0] , ret["ci_auroc"][index][1]])
                    ci_auprc_all.append([ret["ci_auprc"][index][0] , ret["ci_auprc"][index][1]])
                    print(line)
                    #results_file.write(line)
                
               
                # for index, class_auc in enumerate(ret['auc_scores']):
                #     ci_auroc_all.append([ret["ci_auroc"][index][0] , ret["ci_auroc"][index][1]])
                #     ci_auprc_all.append([ret["ci_auprc"][index][0] , ret["ci_auprc"][index][1]])
                #     line = f'{self.val_dl.dataset.CLASSES[index]: <90} & CI AUROC ({ret["ci_auroc"][index][1]:0.3f}, {ret["ci_auroc"][index][0]:0.3f})    CI AUPRC ({ret["ci_auprc"][index][1]:0.3f}, {ret["ci_auprc"][index][0]:0.3f}) ' 
                #     print(line)
                #     results_file.write(line)
            else:

                ci_auroc_all.append([ret["ci_auroc"][0][0] , ret["ci_auroc"][0][1]])
                ci_auprc_all.append([ret["ci_auprc"][0][0] , ret["ci_auprc"][0][1]])

            ci_auroc_all = np.array(ci_auroc_all)
            ci_auprc_all = np.array(ci_auprc_all)

            auc_scores = ret['auc_scores']
            auprc_scores = ret['auprc_scores']

            accute_aurocs = np.mean(auc_scores) if self.args.labels_set != 'pheno' else np.mean(auc_scores[self.levels == 'acute'])
            mixed_aurocs = np.mean(auc_scores) if self.args.labels_set != 'pheno' else np.mean(auc_scores[self.levels == 'mixed'])
            chronic_aurocs = np.mean(auc_scores) if self.args.labels_set != 'pheno' else np.mean(auc_scores[self.levels == 'chronic'])
            
            accute_auprc = np.mean(auprc_scores) if self.args.labels_set != 'pheno' else np.mean(auprc_scores[self.levels == 'acute'])
            mixed_auprc = np.mean(auprc_scores) if self.args.labels_set != 'pheno' else np.mean(auprc_scores[self.levels == 'mixed'])
            chronic_auprc = np.mean(auprc_scores) if self.args.labels_set != 'pheno' else np.mean(auprc_scores[self.levels == 'chronic'])


            accute_aurocs_ci = np.mean(ci_auroc_all, axis=0) if self.args.labels_set != 'pheno' else np.mean(ci_auroc_all[self.levels == 'acute'], axis=0)
            mixed_aurocs_ci = np.mean(ci_auroc_all, axis=0) if self.args.labels_set != 'pheno' else np.mean(ci_auroc_all[self.levels == 'mixed'], axis=0)
            chronic_aurocs_ci = np.mean(ci_auroc_all, axis=0) if self.args.labels_set != 'pheno' else np.mean(ci_auroc_all[self.levels == 'chronic'], axis=0)
            
            accute_auprc_ci = np.mean(ci_auprc_all, axis=0) if self.args.labels_set != 'pheno' else np.mean(ci_auprc_all[self.levels == 'acute'], axis=0)
            mixed_auprc_ci = np.mean(ci_auprc_all, axis=0) if self.args.labels_set != 'pheno' else np.mean(ci_auprc_all[self.levels == 'mixed'], axis=0)
            chronic_auprc_ci = np.mean(ci_auprc_all, axis=0) if self.args.labels_set != 'pheno' else np.mean(ci_auprc_all[self.levels == 'chronic'], axis=0)

            # import pdb; pdb.set_trace()

            line = f"\n\n\n{prefix}  {self.epoch:<3} best mean auc :{ret['auroc_mean']:0.3f} mean auprc {ret['auprc_mean']:0.3f} \n\n\n\
                CI AUROC ({np.mean(ci_auroc_all[:, 0]):0.3f}, {np.mean(ci_auroc_all[:, 1]):0.3f}) CI AUPRC ({np.mean(ci_auprc_all[:, 0]):0.3f}, {np.mean(ci_auprc_all[:, 1]):0.3f}) \n\n\n \
                AUROC accute {accute_aurocs:0.3f} mixed {mixed_aurocs:0.3f} chronic {chronic_aurocs:0.3f}\n\n\n \
                AUROC accute CI ({accute_aurocs_ci[0]:0.3f}, {accute_aurocs_ci[1]:0.3f}) mixed ({mixed_aurocs_ci[0]:0.3f} , {mixed_aurocs_ci[1]:0.3f}) chronic ({chronic_aurocs_ci[0]:0.3f}, {chronic_aurocs_ci[1]:0.3f})\n\n\n \
                AUPRC accute  {accute_auprc:0.3f} mixed {mixed_auprc:0.3f} chronic {chronic_auprc:0.3f} \n\n\n \
                AUPRC accute CI  ({accute_auprc_ci[0]:0.3f}, {accute_auprc_ci[1]:0.3f}) mixed ({mixed_auprc_ci[0]:0.3f},  {mixed_auprc_ci[1]:0.3f}) chronic ({chronic_auprc_ci[0]:0.3f}, {chronic_auprc_ci[1]:0.3f}) \n\n\n\
                " 
            print(line)
            #results_file.write(line)
        else:
            line = f"\n\n\n{prefix}  {self.epoch:<3} mean auc :{ret['auroc_mean']:0.6f} mean auprc {ret['auprc_mean']:0.6f}\n\n\n " 
            print(line)
            #results_file.write(line)

    