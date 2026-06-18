import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class WaveKANLayerOmegaBucket(nn.Module):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        K: int = 8,
        num_buckets: int = 3,
        base_activation=nn.GELU,
        init_omega: str = "logspace",
        omega_min: float = 0.5,
        omega_max: float = 8.0,
        tau: float = 0.25,
        scale_base: float = 1.0,
        scale_wave: float = 1.0,
        tanh_stabilize: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.K = K
        self.M = num_buckets
        self.omega_min = float(omega_min)
        self.omega_max = float(omega_max)
        self.tau = float(tau)
        self.scale_base = float(scale_base)
        self.scale_wave = float(scale_wave)
        self.tanh_stabilize = bool(tanh_stabilize)

        # base branch
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.base_act = base_activation()

        # wave params
        self.omega = nn.Parameter(torch.empty(in_features, K))
        self.phase = nn.Parameter(torch.zeros(in_features, K))

        # wave weights: [out, in, 2K] = [cos-part | sin-part]
        self.wave_weight = nn.Parameter(torch.empty(out_features, in_features, 2 * K))

        # learnable bucket centers in log-space
        init_centers = torch.linspace(math.log(self.omega_min), math.log(self.omega_max), self.M)
        self.log_centers = nn.Parameter(init_centers)  # [M]

        self.reset_parameters(init_omega)

    def reset_parameters(self, init_omega: str):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        nn.init.kaiming_uniform_(self.wave_weight, a=math.sqrt(5) * self.scale_wave)
        nn.init.zeros_(self.phase)

        if init_omega == "logspace":
            w = torch.logspace(math.log10(self.omega_min), math.log10(self.omega_max), self.K)
            self.omega.data.copy_(w.unsqueeze(0).repeat(self.in_features, 1))
        elif init_omega == "uniform":
            nn.init.uniform_(self.omega, self.omega_min, self.omega_max)
        else:
            raise ValueError("init_omega must be one of: ['logspace', 'uniform']")

    def _omega_positive(self) -> torch.Tensor:
        w = F.softplus(self.omega)
        w = torch.clamp(w, min=self.omega_min, max=self.omega_max)
        return w  # [in, K]

    def _wave_bases(self, x2: torch.Tensor, omega_pos: torch.Tensor):
        # x2: [N, in], omega_pos: [in, K]
        if self.tanh_stabilize:
            x2 = torch.tanh(x2)
        arg = x2.unsqueeze(-1) * omega_pos.unsqueeze(0) + self.phase.unsqueeze(0)  # [N, in, K]
        return torch.cos(arg), torch.sin(arg)

    def _bucket_assign(self, omega_pos: torch.Tensor) -> torch.Tensor:
        # omega_pos: [in, K] -> [in, K, M]
        logw = torch.log(torch.clamp(omega_pos, min=1e-6))
        diff2 = (logw.unsqueeze(-1) - self.log_centers.view(1, 1, self.M)) ** 2
        score = -diff2 / max(self.tau, 1e-6)
        a = torch.softmax(score, dim=-1)
        return a

    def forward(self, x: torch.Tensor, return_buckets: bool = False):
        """
        x: [..., in_features]
        """
        assert x.size(-1) == self.in_features, f"Expected last dim {self.in_features}, got {x.size(-1)}"
        orig_shape = x.shape
        x2 = x.reshape(-1, self.in_features)  # [N, in]

        # base branch
        base_out = F.linear(self.base_act(x2), self.base_weight)  # [N, out]

        # wave branch
        omega_pos = self._omega_positive()
        cos_k, sin_k = self._wave_bases(x2, omega_pos)  # [N, in, K]

        Wc = self.wave_weight[:, :, :self.K]   # [out, in, K]
        Ws = self.wave_weight[:, :, self.K:]   # [out, in, K]

        if not return_buckets:
            wave_out = torch.einsum("nik,oik->no", cos_k, Wc) + torch.einsum("nik,oik->no", sin_k, Ws)
            y = base_out + wave_out
            return y.view(*orig_shape[:-1], self.out_features)

        # bucket wave contributions only
        a = self._bucket_assign(omega_pos)  # [in, K, M]
        bucket_outs = []
        for m in range(self.M):
            am = a[:, :, m].unsqueeze(0)  # [1, in, K]
            cos_m = cos_k * am
            sin_m = sin_k * am
            wave_m = torch.einsum("nik,oik->no", cos_m, Wc) + torch.einsum("nik,oik->no", sin_m, Ws)
            bucket_outs.append(wave_m)

        bucket_wave = torch.stack(bucket_outs, dim=1)  # [N, M, out]
        wave_sum = bucket_wave.sum(dim=1)              # [N, out]
        y = base_out + wave_sum

        return (
            y.view(*orig_shape[:-1], self.out_features),
            bucket_wave.view(*orig_shape[:-1], self.M, self.out_features),
        )

    @torch.no_grad()
    def get_debug_info(self):
        omega_pos = self._omega_positive().detach().cpu()
        centers_log = self.log_centers.detach().cpu()
        centers = torch.exp(centers_log)
        return {
            "omega": omega_pos,         # [in, K]
            "log_centers": centers_log, # [M]
            "centers": centers,         # [M]
        }


class AFPrototypeHead(nn.Module):

    def __init__(
        self,
        dim: int,
        num_classes: int,
        num_buckets: int = 3,
        metric: str = "cosine",
        use_gating: bool = True,
        gate_use_log_center: bool = True,
        gate_center_embed: bool = True,
        classwise_gating: bool = True,
        alpha_temperature: float = 1.0,
        use_global_branch: bool = True,
        global_branch_weight: float = 0.35,
    ):
        super().__init__()
        self.dim = dim
        self.num_classes = num_classes
        self.M = num_buckets
        self.metric = metric
        self.use_gating = use_gating
        self.gate_use_log_center = gate_use_log_center
        self.gate_center_embed = gate_center_embed
        self.classwise_gating = classwise_gating
        self.alpha_temperature = float(alpha_temperature)
        self.use_global_branch = use_global_branch
        self.global_branch_weight = float(global_branch_weight)


        self.prototypes = nn.Parameter(torch.randn(num_classes, num_buckets, dim))


        if self.use_global_branch:
            self.global_prototypes = nn.Parameter(torch.randn(num_classes, dim))
        else:
            self.global_prototypes = None

        if use_gating:
            hidden = max(dim // 2, 32)

            if gate_center_embed:
                self.center_mlp = nn.Sequential(
                    nn.Linear(1, max(hidden // 2, 8)),
                    nn.GELU(),
                    nn.Linear(max(hidden // 2, 8), max(hidden // 2, 8)),
                    nn.GELU(),
                )
                center_dim = max(hidden // 2, 8)
            else:
                self.center_mlp = None
                center_dim = 1

            scorer_in_dim = dim * 4 + center_dim
            self.bucket_scorer = nn.Sequential(
                nn.Linear(scorer_in_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1)
            )
        else:
            self.center_mlp = None
            self.bucket_scorer = None

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.prototypes, mean=0.0, std=0.02)
        if self.global_prototypes is not None:
            nn.init.normal_(self.global_prototypes, mean=0.0, std=0.02)

    def _dist(self, z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:

        if self.metric == "cosine":
            z_n = F.normalize(z, dim=-1)
            p_n = F.normalize(p, dim=-1)
            return 1.0 - torch.einsum("bmd,cmd->bcm", z_n, p_n)
        elif self.metric in ["l2", "euclidean"]:
            return ((z.unsqueeze(1) - p.unsqueeze(0)) ** 2).sum(dim=-1)
        else:
            raise ValueError("metric must be 'cosine' or 'l2'")

    def _global_dist(self, g: torch.Tensor, p: torch.Tensor) -> torch.Tensor:

        if self.metric == "cosine":
            g_n = F.normalize(g, dim=-1)
            p_n = F.normalize(p, dim=-1)
            return 1.0 - torch.einsum("bd,cd->bc", g_n, p_n)
        elif self.metric in ["l2", "euclidean"]:
            return ((g.unsqueeze(1) - p.unsqueeze(0)) ** 2).sum(dim=-1)
        else:
            raise ValueError("metric must be 'cosine' or 'l2'")

    def _build_center_feat(self, bucket_centers: torch.Tensor, B: int, C: int):

        if bucket_centers is None:
            c = torch.zeros(1, 1, self.M, 1, device=self.prototypes.device)
        else:
            c = bucket_centers.view(1, 1, self.M, 1).to(self.prototypes.device)
            if not self.gate_use_log_center:
                # 修正原代码中这个开关无效的问题
                c = torch.exp(c)

        if self.center_mlp is not None:
            c = self.center_mlp(c)
        return c.expand(B, C, -1, -1)

    def _select_pred_alpha(self, alpha_bcm: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:

        pred = logits.argmax(dim=1)  # [B]
        idx = torch.arange(alpha_bcm.size(0), device=alpha_bcm.device)
        alpha_pred = alpha_bcm[idx, pred]  # [B, M]
        return alpha_pred

    def forward(self, z: torch.Tensor, g: torch.Tensor = None, bucket_centers: torch.Tensor = None):

        assert z.dim() == 3 and z.size(1) == self.M and z.size(2) == self.dim, \
            f"Expected z [B,{self.M},{self.dim}] got {tuple(z.shape)}"

        B = z.size(0)
        C = self.num_classes


        if self.use_gating:
            z_expand = z.unsqueeze(1).expand(B, C, self.M, self.dim)           # [B,C,M,D]
            p_expand = self.prototypes.unsqueeze(0).expand(B, C, self.M, self.dim)  # [B,C,M,D]
            c_expand = self._build_center_feat(bucket_centers, B, C)           # [B,C,M,Cd]

            gate_feat = torch.cat([
                z_expand,
                p_expand,
                z_expand - p_expand,
                z_expand * p_expand,
                c_expand
            ], dim=-1)  # [B,C,M,4D+Cd]

            scores = self.bucket_scorer(gate_feat).squeeze(-1)  # [B,C,M]
            scores = scores / max(self.alpha_temperature, 1e-6)
            alpha_bcm = torch.softmax(scores, dim=-1)
        else:
            alpha_bcm = torch.full(
                (B, C, self.M),
                1.0 / self.M,
                device=z.device,
                dtype=z.dtype
            )

        dist_bcm = self._dist(z, self.prototypes)               # [B,C,M]
        dist_bucket = (dist_bcm * alpha_bcm).sum(dim=-1)       # [B,C]


        if self.use_global_branch and (g is not None) and (self.global_prototypes is not None):
            dist_global = self._global_dist(g, self.global_prototypes)  # [B,C]
            dist_total = (1.0 - self.global_branch_weight) * dist_bucket + self.global_branch_weight * dist_global
        else:
            dist_global = None
            dist_total = dist_bucket

        logits = -dist_total
        alpha_pred = self._select_pred_alpha(alpha_bcm, logits)  # [B,M]

        aux = {
            "alpha_bcm": alpha_bcm,
            "alpha_pred": alpha_pred,
            "dist_bcm": dist_bcm,
            "dist_bucket": dist_bucket,
            "dist_global": dist_global,
            "dist_total": dist_total,
        }
        return logits, alpha_bcm, aux

    @torch.no_grad()
    def update_prototypes_ema(self, z: torch.Tensor, y: torch.Tensor, g: torch.Tensor = None, momentum: float = 0.95):
        assert z.dim() == 3, f"Expected z [B,M,D], got {tuple(z.shape)}"
        assert y.dim() == 1 and y.size(0) == z.size(0), f"Expected y [B], got {tuple(y.shape)}"

        classes = torch.unique(y)
        for c in classes.tolist():
            mask = (y == c)
            if mask.any():
                proto_batch = z[mask].mean(dim=0)  # [M,D]
                self.prototypes.data[c] = momentum * self.prototypes.data[c] + (1.0 - momentum) * proto_batch

                if self.metric == "cosine":
                    self.prototypes.data[c] = F.normalize(self.prototypes.data[c], dim=-1)

                if self.use_global_branch and (self.global_prototypes is not None) and (g is not None):
                    g_batch = g[mask].mean(dim=0)  # [D]
                    self.global_prototypes.data[c] = momentum * self.global_prototypes.data[c] + (1.0 - momentum) * g_batch
                    if self.metric == "cosine":
                        self.global_prototypes.data[c] = F.normalize(self.global_prototypes.data[c], dim=-1)

    @torch.no_grad()
    def init_prototypes_from_batch(self, z: torch.Tensor, y: torch.Tensor, g: torch.Tensor = None):
        self.update_prototypes_ema(z=z, y=y, g=g, momentum=0.0)


class SpatialBucketPooling(nn.Module):
    def __init__(self, mode: str = "mean"):
        super().__init__()
        if mode not in ["mean", "max"]:
            raise ValueError("mode must be 'mean' or 'max'")
        self.mode = mode

    def forward(self, bucket_feat: torch.Tensor) -> torch.Tensor:
        """
        bucket_feat: [B, H, W, M, D]
        return: [B, M, D]
        """
        assert bucket_feat.dim() == 5, f"Expected [B,H,W,M,D], got {tuple(bucket_feat.shape)}"
        if self.mode == "mean":
            return bucket_feat.mean(dim=(1, 2))  # [B, M, D]
        else:
            return bucket_feat.amax(dim=(1, 2))  # [B, M, D]


class WaveKANOmegaBucketProtoModel2D(nn.Module):

    def __init__(
        self,
        in_bands: int,
        num_classes: int,
        layers_dim=(64, 128),
        K: int = 8,
        num_buckets: int = 3,
        tau: float = 0.25,
        metric: str = "cosine",
        use_gating: bool = True,
        bn: bool = True,
        pool_mode: str = "mean",
        classwise_gating: bool = True,
        alpha_temperature: float = 1.0,
        use_global_branch: bool = True,
        global_branch_weight: float = 0.35,
    ):
        super().__init__()
        dims = [in_bands] + list(layers_dim)
        self.M = num_buckets
        self.D = dims[-1]
        self.metric = metric

        self.blocks = nn.ModuleList()
        for idx, (in_f, out_f) in enumerate(zip(dims[:-1], dims[1:])):
            is_last = (idx == len(dims) - 2)
            if not is_last:
                self.blocks.append(nn.ModuleDict({
                    "layer": WaveKANLayerOmegaBucket(in_f, out_f, K=K, num_buckets=num_buckets, tau=tau),
                    "bn": nn.BatchNorm2d(out_f) if bn else nn.Identity()
                }))
            else:
                self.last = nn.ModuleDict({
                    "layer": WaveKANLayerOmegaBucket(in_f, out_f, K=K, num_buckets=num_buckets, tau=tau),
                    "bn_y": nn.BatchNorm2d(out_f) if bn else nn.Identity(),
                    "bn_bucket": nn.BatchNorm2d(out_f) if bn else nn.Identity(),
                })

        self.spatial_pool = SpatialBucketPooling(mode=pool_mode)

        self.head = AFPrototypeHead(
            dim=self.D,
            num_classes=num_classes,
            num_buckets=num_buckets,
            metric=metric,
            use_gating=use_gating,
            gate_use_log_center=True,
            gate_center_embed=True,
            classwise_gating=classwise_gating,
            alpha_temperature=alpha_temperature,
            use_global_branch=use_global_branch,
            global_branch_weight=global_branch_weight,
        )

    def _apply_pointwise(self, x_bchw: torch.Tensor, layer: WaveKANLayerOmegaBucket) -> torch.Tensor:
        B, Cin, H, W = x_bchw.shape
        x_bhwc = x_bchw.permute(0, 2, 3, 1).contiguous()
        y_bhwc = layer(x_bhwc)
        y_bchw = y_bhwc.permute(0, 3, 1, 2).contiguous()
        return y_bchw

    def _get_bucket_id_from_alpha(self, alpha: torch.Tensor, logits: torch.Tensor = None) -> torch.Tensor:
        """
        alpha:
          - [B, M]
          - [B, C, M]
        """
        if alpha.dim() == 2:
            return alpha.argmax(dim=1)

        if alpha.dim() == 3:
            assert logits is not None, "logits is required when alpha has shape [B,C,M]"
            pred = logits.argmax(dim=1)  # [B]
            idx = torch.arange(alpha.size(0), device=alpha.device)
            alpha_pred = alpha[idx, pred]  # [B,M]
            return alpha_pred.argmax(dim=1)

        raise ValueError(f"Unsupported alpha shape: {tuple(alpha.shape)}")

    def _get_bucket_id_from_prototype(self, logits: torch.Tensor, z: torch.Tensor) -> torch.Tensor:

        pred = logits.argmax(dim=1)        # [B]
        p = self.head.prototypes[pred]     # [B, M, D]

        if self.metric == "cosine":
            z_n = F.normalize(z, dim=-1)
            p_n = F.normalize(p, dim=-1)
            dist = 1.0 - (z_n * p_n).sum(dim=-1)  # [B, M]
        else:
            dist = ((z - p) ** 2).sum(dim=-1)     # [B, M]

        return dist.argmin(dim=1)

    def _get_bucket_id_from_energy(self, z: torch.Tensor) -> torch.Tensor:
        bucket_score = z.abs().mean(dim=-1)   # [B, M]
        return bucket_score.argmax(dim=1)

    @torch.no_grad()
    def update_prototypes_ema(self, z: torch.Tensor, y: torch.Tensor, g: torch.Tensor = None, momentum: float = 0.95):
        self.head.update_prototypes_ema(z=z, y=y, g=g, momentum=momentum)

    @torch.no_grad()
    def init_prototypes_from_batch(self, z: torch.Tensor, y: torch.Tensor, g: torch.Tensor = None):
        self.head.init_prototypes_from_batch(z=z, y=y, g=g)

    def forward(
        self,
        x: torch.Tensor,
        return_debug: bool = False,
        return_bucket_id: bool = False,
        bucket_id_mode: str = "alpha",
    ):
        assert x.dim() == 4, f"Expected input [B,C,H,W], got {tuple(x.shape)}"
        assert bucket_id_mode in ["alpha", "prototype", "energy"]

        feat = x


        for blk in self.blocks:
            feat = self._apply_pointwise(feat, blk["layer"])
            feat = blk["bn"](feat)

        B, Cin, H, W = feat.shape
        feat_bhwc = feat.permute(0, 2, 3, 1).contiguous()  # [B, H, W, Cin]
        y_bhwc, bucket_wave_bhwmd = self.last["layer"](feat_bhwc, return_buckets=True)

        # y branch BN
        y_bchw = y_bhwc.permute(0, 3, 1, 2).contiguous()   # [B, D, H, W]
        y_bchw = self.last["bn_y"](y_bchw)


        bucket_bm_dhw = bucket_wave_bhwmd.permute(0, 3, 4, 1, 2).contiguous()
        bucket_bm_dhw = bucket_bm_dhw.view(B * self.M, self.D, H, W)
        bucket_bm_dhw = self.last["bn_bucket"](bucket_bm_dhw)
        bucket_bm_dhw = bucket_bm_dhw.view(B, self.M, self.D, H, W)
        bucket_bhwmd = bucket_bm_dhw.permute(0, 3, 4, 1, 2).contiguous()  # [B,H,W,M,D]

        z = self.spatial_pool(bucket_bhwmd)     # [B, M, D]
        g = y_bchw.mean(dim=(2, 3))             # [B, D] 全局分支特征

        bucket_centers_log = self.last["layer"].log_centers  # [M]
        logits, alpha, head_aux = self.head(z, g=g, bucket_centers=bucket_centers_log)

        if return_bucket_id:
            if bucket_id_mode == "alpha":
                bucket_id = self._get_bucket_id_from_alpha(alpha, logits=logits)
            elif bucket_id_mode == "prototype":
                bucket_id = self._get_bucket_id_from_prototype(logits, z)
            elif bucket_id_mode == "energy":
                bucket_id = self._get_bucket_id_from_energy(z)
        else:
            bucket_id = None

        if not return_debug and not return_bucket_id:
            return logits, alpha, z

        if not return_debug and return_bucket_id:
            return logits, alpha, z, bucket_id

        debug = self.last["layer"].get_debug_info()
        debug["g"] = g.detach().cpu()
        debug["alpha_pred"] = head_aux["alpha_pred"].detach().cpu()
        debug["alpha_bcm"] = head_aux["alpha_bcm"].detach().cpu()
        debug["dist_bucket"] = head_aux["dist_bucket"].detach().cpu()
        if head_aux["dist_global"] is not None:
            debug["dist_global"] = head_aux["dist_global"].detach().cpu()

        if return_debug and not return_bucket_id:
            return logits, alpha, z, debug

        return logits, alpha, z, bucket_id, debug
