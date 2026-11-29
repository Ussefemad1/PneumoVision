import torch
from torch import nn

# Helper and layer classes remain unchanged from your existing architecture:
import torch
from torch import nn
from einops import rearrange, repeat
import timm

# Define the necessary helper classes if not already defined

def pair(t):
    return t if isinstance(t, tuple) else (t, t)
class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x

# Define the CXR encoder
class CXRTransformer(nn.Module):
    def __init__(self, model_name, image_size, patch_size, dim, depth, heads, mlp_dim, dropout=0., emb_dropout=0., dim_head=64):
        super().__init__()
        self.feature_extractor = timm.create_model(
            model_name=model_name,
            pretrained=True,
            in_chans=3,
            img_size=image_size,
            num_classes=0,  # We will use it as a feature extractor
        )

        # Fusion heads read `.feats_dim` to size their classifier
        # (Classifier(self.cxr_model.feats_dim, args)). CXRModels defines it;
        # this class did not, so it could not be swapped in without an
        # AttributeError. timm exposes the embedding width as num_features --
        # 384 for vit_small_patch16_384.
        self.feats_dim = self.feature_extractor.num_features
        # UnimodalCXRConfidence (c-unimodal_cxr, Round 2) sizes its token-level
        # confidence head from `.full_feats_dim`, which only the EHR/text encoders
        # defined -- so c-unimodal_cxr raised AttributeError at construction.
        # Patch tokens have the same width as the pooled feature. See
        # docs/model_track_notes.md, "c-unimodal_cxr".
        self.full_feats_dim = self.feats_dim
        # Length of the sequence this encoder returns, CLS included. The fusion
        # heads size their per-token temperature from it instead of assuming the
        # paper's 577 (see cxr_max_seq_len in fusion.py), so a backbone with a
        # different patch size can be swapped in.
        self.n_tokens = (image_size // patch_size) ** 2 + 1

        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'
        
        num_patches = (image_height // patch_height) * (image_width // patch_width) + 1 

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.to_latent = nn.Identity()

    def forward(self, img):
        x = self.feature_extractor.forward_features(img)

        b, n, _ = x.shape
        
        v_cxr= x

        # cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=b)
        # x = torch.cat((cls_tokens, x), dim=1)
        # x += self.pos_embedding[:, :(n + 1)]
        # x = self.dropout(x)

        # v_cxr= self.transformer(x)

        cls = self.to_latent(v_cxr[:, 0])
        return v_cxr, cls

class RadDinoEncoder(nn.Module):
    """microsoft/rad-dino, exposing the interface CXRTransformer does.

    A drop-in alternative to the paper's ImageNet ViT, selected with
    `--cxr_encoder rad-dino`. RAD-DINO is a DINOv2 ViT-B/14 pretrained on chest
    radiographs; at 384 px it returns 730 tokens (384/14 = 27, 27^2 + 1 CLS) of
    width 768, against the ViT's 577 of width 384.

    Most of the backbone stays frozen. 86.6M trainable parameters against the
    ~5k paired radiographs in these cohorts overfits badly -- the same failure
    the augmentation and learning-rate experiments exposed on a model a quarter
    the size -- so only the last `unfreeze_last` of 12 blocks, plus the final
    norm, are trained.

    Lives here rather than in a Colab patch because Rounds 2 and 3 have to
    rebuild this encoder from a clean clone to load a checkpoint trained with it.

    Caveat for anything reported from it: RAD-DINO was pretrained on MIMIC-CXR's
    official training split, which very likely contains these test patients, so
    a score from it is an upper bound rather than a clean measurement.
    """

    HF_NAME = 'microsoft/rad-dino'

    def __init__(self, image_size=384, unfreeze_last=4):
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(self.HF_NAME)
        self.feats_dim = self.backbone.config.hidden_size
        self.full_feats_dim = self.feats_dim

        # DINOv2 embeds patches with a stride-`patch` convolution, so the grid
        # is a floor division and the input need not be an exact multiple.
        # 384 is not: 384 = 27*14 + 6, so a 6-pixel strip at the right and
        # bottom edges falls outside the last patch and is not seen. 384 is
        # kept anyway because it is the resolution the ViT-Small baseline uses,
        # and an encoder comparison is only clean if both read the same input.
        # 392 (28*14) would be the exact size for this backbone; worth trying.
        patch = self.backbone.config.patch_size
        grid = image_size // patch
        self.n_tokens = grid * grid + 1
        self.cropped_px = image_size - grid * patch

        blocks = self.backbone.encoder.layer
        self.n_blocks = len(blocks)
        self.unfrozen = max(0, min(unfreeze_last, self.n_blocks))

        for p in self.backbone.parameters():
            p.requires_grad = False
        for blk in blocks[self.n_blocks - self.unfrozen:]:
            for p in blk.parameters():
                p.requires_grad = True
        # The final norm is always trained: it is tiny, and leaving it frozen
        # holds the output distribution at the pretraining one.
        for p in self.backbone.layernorm.parameters():
            p.requires_grad = True

    def forward(self, img):
        v_cxr = self.backbone(pixel_values=img).last_hidden_state
        return v_cxr, v_cxr[:, 0]
