import argparse
import os
import sys


def _default_num_workers():
    # Windows uses the spawn start method for DataLoader workers, which re-imports
    # the entrypoint in every worker. Default to in-process loading there.
    return 0 if sys.platform == 'win32' else 16


def args_parser():
    parser = argparse.ArgumentParser(description='arguments')

    parser.add_argument('--modalities', default="EHR-CXR-RR-DN", type=str, help='specify the desired data modalities')
    parser.add_argument('--pretraining', default="EHR", type=str, help='which modality do you want to pretrain')
    parser.add_argument('--H_mode', default="medfuse", type=str, help='predefined-hierarchical or relevancy-based-hierarchical')
    parser.add_argument('--order', default=None, type=str, help='specify the order of the modalities if predefined')
    parser.add_argument('--layer_after', default=4, type=int, help='apply mmtm module after fourth layer -1 indicates mmtm after every layer')
    parser.add_argument('--layers', default=1, type=int, help='number of lstm stacked modules')
    parser.add_argument('--vision_num_classes', default=14, type=int, help='number of classes')
    parser.add_argument('--retrieve_cxr', default="recent", type=str, help='recent or all')
    parser.add_argument('--load_cxr', type=str, default=None, help='state dir path')
    parser.add_argument('--load_ehr', type=str, default=None, help='state dir path')
    parser.add_argument('--load_dn', type=str, default=None, help='state dir path')
    parser.add_argument('--load_rr', type=str, default=None, help='state dir path')
    
    parser.add_argument('--load_cxr_1', type=str, default=None, help='state dir path')
    parser.add_argument('--load_ehr_1', type=str, default=None, help='state dir path')
    parser.add_argument('--load_dn_1', type=str, default=None, help='state dir path')
    parser.add_argument('--load_rr_1', type=str, default=None, help='state dir path')
    
    parser.add_argument('--load_cxr_2', type=str, default=None, help='state dir path')
    parser.add_argument('--load_ehr_2', type=str, default=None, help='state dir path')
    parser.add_argument('--load_dn_2', type=str, default=None, help='state dir path')
    parser.add_argument('--load_rr_2', type=str, default=None, help='state dir path')
    
    parser.add_argument('--load_cxr_3', type=str, default=None, help='state dir path')
    parser.add_argument('--load_ehr_3', type=str, default=None, help='state dir path')
    parser.add_argument('--load_dn_3', type=str, default=None, help='state dir path')
    parser.add_argument('--load_rr_3', type=str, default=None, help='state dir path')
    
    parser.add_argument('--ablation', type=str, default=None, help='state dir path')
    
    parser.add_argument('--inspect_model', type=str, default=None, help='state dir path')
    parser.add_argument('--stat_test', type=str, default=None, help='state dir path')
    
    parser.add_argument('--load_early', type=str, default=None, help='state dir path')
    parser.add_argument('--load_joint', type=str, default=None, help='state dir path')
    parser.add_argument('--load_late', type=str, default=None, help='state dir path')
    parser.add_argument('--load_model_1', type=str, default=None, help='state dir path')
    parser.add_argument('--load_model_2', type=str, default=None, help='state dir path')
    parser.add_argument('--load_model_3', type=str, default=None, help='state dir path')
    parser.add_argument('--cxr_encoder', type=str, default=None, help='state dir path')
    # How many of RAD-DINO's 12 transformer blocks are trainable; the rest stay
    # frozen. 0 freezes the whole backbone. Ignored by every other encoder.
    parser.add_argument('--raddino_unfreeze', type=int, default=4,
                        help='trainable blocks at the top of the RAD-DINO backbone')
    parser.add_argument('--ehr_encoder', type=str, default=None, help='state dir path')
    parser.add_argument('--text_encoder', type=str, default=None, help='state dir path')
    # Read by models/text_models.py (Text_encoder) for BOTH the BertModel and its
    # tokenizer -- the encoder every Round 2 / 2b / 3 trainer builds. It must
    # match the BERT the loaded checkpoint was trained with: a different model
    # loads without error but tokenizes with the wrong vocabulary.
    parser.add_argument('--bert_model_name', type=str, default='emilyalsentzer/Bio_ClinicalBERT',
                        help='Hugging Face BERT for the RR/DN text encoder (model and tokenizer). '
                             'Default is the paper\'s Bio_ClinicalBERT.')
    parser.add_argument('--classifier', type=str, default=None, help='state dir path')
    parser.add_argument('--loss', type=str, default=None, help='state dir path')
    parser.add_argument('--output_dim_cxr', type=int, default=512, help='state dir path')
    parser.add_argument('--output_dim_rr', type=int, default=512, help='state dir path')
    parser.add_argument('--text_pooling', type=str, default='repo', choices=['repo', 'masked'],
                        help="repo: mean over chunks per position, padding included (original). masked: mean over the "
                             "real tokens of all chunks of a note, padding excluded (Farida's 'better averaging')")
    parser.add_argument('--text_lora_rank', type=int, default=0, help='>0: LoRA adapters on BERT query/value (0 = off)')
    parser.add_argument('--text_lora_alpha', type=float, default=16.0, help='LoRA scaling alpha')
    parser.add_argument('--text_lora_dropout', type=float, default=0.1, help='LoRA dropout')
    parser.add_argument('--text_max_chunks', type=int, default=0, help='>0: keep only the first N 512-token chunks per note')
    parser.add_argument('--output_dim_dn', type=int, default=512, help='state dir path')
    parser.add_argument('--output_dim', type=int, default=512, help='state dir path')
    parser.add_argument('--image_size', type=int, default=384, help='state dir path')
    parser.add_argument('--patch_size', type=int, default=16, help='state dir path')
    parser.add_argument('--emb_dropout', type=float, default=0., help='state dir path')
    parser.add_argument('--pretrained_model', type=str, default=None, help='state dir path')
    parser.add_argument('--freeze', type=str, default=None, help='state dir path')
    parser.add_argument('--use_cls_token',  type=str, default='mean', help='Use CLS token instead of mean pooling')

    parser.add_argument('--resize', default=256, type=int, help='number of epochs to train')
    parser.add_argument('--crop', default=224, type=int, help='number of epochs to train')

    parser.add_argument('--vision-backbone', default='densenet121', type=str, help='[densenet121, densenet169, densenet201]')
    parser.add_argument('--pretrained', dest='pretrained', action='store_true',  help='load imagenet pretrained model')
    parser.add_argument('--eval', dest='eval', action='store_true',  help='eval the pretrained models on val and test split')

    parser.add_argument('--network', type=str)
    parser.add_argument('--fusion_type', type=str, default='fused_ehr', help='train or eval for [fused_ehr, fused_cxr, uni_cxr, uni_ehr]')
    parser.add_argument('--calibration', type=str, default=None, help='calibrate or not')
    
    parser.add_argument('--run_method', type=str, default='fine_tune', help='train or eval for [fused_ehr, fused_cxr, uni_cxr, uni_ehr]')
    parser.add_argument('--task', type=str, default='phenotyping', help='train or eval for phenotyping, pneumonia-48h, in-hospital-mortality, decompensation, length-of-stay')
    parser.add_argument('--labels_set', type=str, default='pheno', help='pheno, radiology')

    parser.add_argument('--data_ratio', type=float, default=1.0, help='percentage of uppaired data samples')
    parser.add_argument('--mmtm_ratio', type=float, default=4, help='mmtm ratio hyperparameter')
    parser.add_argument('--daft_activation', type=str, default='linear', help='daft activation ')

    parser.add_argument('--fusion', type=str, default='joint', help='train or eval for [early late joint]')
    parser.add_argument('--fuser', type=str, default=None, help='LSTM or Transformer')


    parser.add_argument('--dim', type=int, default=None,
                        help='number of hidden units')
    parser.add_argument('--depth', type=int, default=None,
                        help='number of bi-LSTMs')
    parser.add_argument('--epochs', type=int, default=100,
                        help='number of chunks to train')
    parser.add_argument('--load_state', type=str, default=None, help='state dir path')
    parser.add_argument('--load_state_cxr', type=str, default=None, help='state dir path')
    parser.add_argument('--load_state_ehr', type=str, default=None, help='state dir path')
    parser.add_argument('--mode', type=str, default="train",
                        help='mode: train or test')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--resume', dest='resume', help='resume training from state to load', action='store_true')
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--num_classes', type=int, default=25)
    parser.add_argument('--patience', type=int, default=15, help='number of epoch to wait for best')

    parser.add_argument('--rec_dropout', type=float, default=0.0,
                        help="dropout rate for recurrent connections")
    parser.add_argument('--timestep', type=float, default=1.0,
                        help="fixed timestep used in the dataset")
    parser.add_argument('--imputation', type=str, default='previous')
    parser.add_argument('--lr', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--align', type=float, default=0.0, help='align weight')
    
    parser.add_argument('--weight_high', type=float, default=1, help='weight for high confidence')
    parser.add_argument('--weight_low', type=float, default=1, help='weight for low confidence')
    parser.add_argument('--weight_late', type=float, default=1, help='weight for late')
    parser.add_argument('--ehr_confidence_threshold', type=float, default=0.3, help='confidence threshold')
    parser.add_argument('--cxr_confidence_threshold', type=float, default=0.3, help='confidence threshold')
    parser.add_argument('--rr_confidence_threshold', type=float, default=0.3, help='confidence threshold')
    parser.add_argument('--dn_confidence_threshold', type=float, default=0.3, help='confidence threshold')
    
    parser.add_argument('--patch_output_dim', type=int, default=512, help='patch dimensions')

    parser.add_argument('--data_pairs', type=str, default='paired', help='paired, unpaired')
    parser.add_argument('--missing_token', type=str, default=None, help='zeros, learnable')

    parser.add_argument('--beta_1', type=float, default=0.9,
                        help='beta_1 param for Adam optimizer')
    parser.add_argument('--normalizer_state', type=str, default=None,
                        help='Path to a state file of a normalizer. Leave none if you want to '
                                'use one of the provided ones.')

    parser.add_argument('--ehr_data_dir', type=str, default=None,
                        help='Directory holding the extracted MIMIC-IV data (the output of '
                             'mimic4extract): expects <task>/train_listfile.csv, <task>/train/, '
                             '<task>/test/ and root/all_stays.csv.')
    parser.add_argument('--cxr_data_dir', type=str, default=None,
                        help='Directory holding MIMIC-CXR-JPG: expects resized/, '
                             'mimic-cxr-2.0.0-metadata.csv, mimic-cxr-2.0.0-chexpert.csv '
                             'and mimic-cxr-ehr-split.csv.')
    parser.add_argument('--save_dir', type=str, help='Directory relative which all output files are stored',
                    default='checkpoints')
    parser.add_argument('--notes_data_dir', type=str,
                        help='Directory containing the MIMIC-IV note CSVs (discharge.csv, '
                             'radiology.csv). Only required when --modalities includes '
                             'RR, DN or CXRR.',
                        default=None)
    parser.add_argument('--listfile_dir', type=str, default=None,
                        help='Directory holding the decompensation / length-of-stay listfiles. '
                             'Defaults to --ehr_data_dir.')
    parser.add_argument('--num_workers', type=int, default=_default_num_workers(),
                        help='DataLoader worker processes. Defaults to 0 on Windows, where the '
                             'spawn start method makes worker processes expensive and fragile.')
    parser.add_argument('--bootstrap_iters', type=int, default=1000,
                        help='Bootstrap resamples per class for the AUROC/AUPRC confidence '
                             'intervals (Trainer.computeAUROC). 1000 is the paper setting; '
                             'lower it only for smoke tests on synthetic data.')
    parser.add_argument('--frozen_readers_eval', action='store_true',
                        help='Round 2 / 2b only (c-unimodal_*, temp_c-unimodal_*): keep every '
                             'fully frozen submodule (the reader -- BERT, LSTM, ViT) in eval mode '
                             'while the head trains, so frozen-BERT dropout stays off as it was '
                             'when the reader was trained and evaluated. Off by default (released '
                             'behaviour: model.train() turns that dropout on). Never affects '
                             'Round 3.')
    parser.add_argument('--cxr_token_confidence', action='store_true',
                        help='Feed the CXR confidence predictor the ViT patch tokens (one '
                             'confidence per patch) instead of the CLS vector (one per image, '
                             'the released code). Applies to Round 2, 2b and 3 together. '
                             'Off by default; a planned ablation.')
    parser.add_argument('--cache_frozen_logits', action='store_true',
                        help='Round 2b only (temp_c-unimodal_*): run the frozen reader and '
                             'confidence head over the validation split once, keep the '
                             'pre-temperature confidence logits on CPU and replay them every '
                             'epoch instead of re-running the reader. Numerically equivalent '
                             '(same batches, order, loss, ECE, checkpoints); needs '
                             '--frozen_readers_eval. Off by default (released behaviour).')
    parser.add_argument('--late_weights_per_class', action='store_true',
                        help='Round 3 (c-msma): normalise the masked late-fusion weights per '
                             'class, so each class sums to 1 over the present columns. Off by '
                             'default: upstream normalises over columns x classes together '
                             '(each of 25 classes then sums to ~1/25). No effect with 1 class.')
    parser.add_argument('--mask_missing_tokens', action='store_true',
                        help='Round 3 (c-msma) ablation: an absent modality (empty note, '
                             'blank X-ray) adds no tokens to the high/low pools. Off by default '
                             '(upstream: their "phantom" tokens enter the pools).')
    parser.add_argument('--missing_image_as_absent', action='store_true',
                        help='--data_pairs partial: a selected X-ray whose file is not on disk '
                             '(or has no CheXpert row) is treated as a missing modality '
                             '(zero image, pairs False) '
                             'instead of raising KeyError. Off by default; record its use.')


    # args = argParser.parse_args()
    return parser


def validate_data_dirs(args):
    """Fail early and clearly on unset or missing data directories.

    These used to default to the authors' cluster paths
    (/scratch/fs999/shamoutlab/...), so a missing flag surfaced as a
    FileNotFoundError deep inside the loaders, naming a machine nobody on this
    project has ever used. Call this right after parse_args().
    """
    required = [
        ('--ehr_data_dir', args.ehr_data_dir,
         'the extracted MIMIC-IV data (output of mimic4extract)'),
        ('--cxr_data_dir', args.cxr_data_dir,
         'MIMIC-CXR-JPG (the directory containing resized/)'),
    ]

    for flag, value, description in required:
        if not value:
            raise ValueError(
                f"{flag} is not set. Point it at {description}. "
                "There is no default -- the authors' original default was a path "
                "on their own cluster."
            )
        if not os.path.isdir(value):
            raise FileNotFoundError(f"{flag} does not exist: {value}")
