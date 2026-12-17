import torch
from core.layer_aggregation import aggregate_layer_logits
from models.atom_readout import atom_readout
from models.token_attention import token_attention
from core.audit import finite as audit_finite, fail as audit_fail
import torch.nn as nn
import torch.nn.functional as F


class SafeBatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d that won't crash when batch has a single element.

    PyTorch BatchNorm in training mode requires >1 value per channel. For rare
    batches with only one node (e.g., single-atom molecules), we fall back to
    an identity mapping to keep training running.
    """

    def forward(self, input):
        # input: (N, C) or (N, C, L)
        if self.training:
            try:
                n = input.size(0)
            except Exception:
                n = None
            if n == 1:
                return input
        return super().forward(input)
from torch_geometric.nn import (
    GINConv, GCNConv, GATConv, TransformerConv,
    global_mean_pool, global_max_pool, global_add_pool
)
from torch_geometric.utils import to_dense_batch

# MolMCL (multi-channel) graph encoder
try:
    from models.molmcl_graph_encoder import MolMCLGraphEncoder
except Exception:
    MolMCLGraphEncoder = None
from torch.nn import TransformerEncoder, TransformerEncoderLayer, MultiheadAttention

try:
    from scipy.optimize import linear_sum_assignment
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


class ProtoGNNDynamicMergingModel(nn.Module):
    """
    A flexible multi-layer GNN + multi-layer Transformer model
    that supports multiple GNN architectures (GIN, GCN, GAT, GMT):

    1) Multi-step cross-attention between graph + text each layer
    2) Hierarchical prototypes for both graph and text (if enabled)
    3) Multi-modal dynamic prototype merging with an option to require
       that both sides are close before merging
    4) Local top-k prototype selection during inference: only the top-k
       prototypes are actively used, others are masked (speeds up or
       clarifies the interpretability).
    5) Fine-grained contrastive regularization at the prototype level
       (optionally multi-label or multi-class).
    6) Support for different GNN architectures:
       - GIN: Graph Isomorphism Network
       - GCN: Graph Convolutional Network
       - GAT: Graph Attention Network
       - GMT: Graph Multi-head Transformer
    """

    def __init__(
        self,
        # Basic inputs for GNN + text dims (required parameters)
        gnn_input_dim: int,
        text_input_dim: int,

        # Text embedding projection (optional)
        # When upstream text encoder outputs high-dim embeddings (e.g., SciBERT=768),
        # enable this to learn a projection to a smaller dimension (default=256)
        # while keeping the rest of the model unchanged.
        enable_text_input_projection: bool = True,
        text_input_projection_dim: int = 256,
        
        # Task configuration (NEW: Task type parameterized)
        task_type: str = "classification",  # "classification" or "regression"
        num_classes: int = None,           # Classification task: number of classes
        num_targets: int = None,           # Regression task: number of targets
        num_prototypes: int = None,        # Regression task: number of prototypes
        value_range: tuple = None,         # Regression task: value range (min, max)
        similarity_tolerance: float = 0.1, # Regression task: similarity tolerance
        
        # GNN architecture selection (optional parameters with defaults)
        gnn_type: str = "gin",  # "gin", "gcn", "gat", "gmt", "molmcl"
        # MolMCL (only used when gnn_type starts with "molmcl")
        molmcl_checkpoint: str = None,
        molmcl_num_layer: int = 5,
        molmcl_emb_dim: int = 300,
        molmcl_atom_feat_dim: int = None,
        molmcl_bond_feat_dim: int = 14,
        molmcl_aggr_head: int = 4,
        molmcl_temperature: float = 0.5,
        molmcl_act: str = "softmax",
        molmcl_normalize: bool = False,
        molmcl_use_prompt: bool = True,
        molmcl_freeze_aggr: bool = True,
        gnn_hidden_dims=(64, 64, 64),
        text_hidden_dim=64,
        text_num_layers=2,
        num_proto_per_class=5,
        device=torch.device("cpu"),
        dropout=0.1,
        num_heads=4,
        
        # Layer interaction configuration parameters
        interaction_mode="all_layers",
        interaction_layers=None,
        text_interaction_mapping="sequential", 
        custom_mapping=None,
        
        # Unified prototypes configuration
        use_unified_prototypes=True,
        fusion_hidden_dim=None,  # If None, automatically set to max(gnn_hidden_dims[-1], text_hidden_dim)
        
        # Alignment unified prototypes configuration (new)
        use_alignment_unified_prototypes=False,  # Enable alignment unified prototypes mode
        alignment_hidden_dim=None,  # Unified space dimension, default is max(gnn_hidden_dims[-1], text_hidden_dim)
        enable_inter_class_contrastive=False,  # Enable inter-class prototype contrastive learning
        
        # GAT specific parameters
        gat_heads=4,
        gat_concat=True,
        gat_dropout=0.1,
        
        # GMT specific parameters
        gmt_num_heads=8,
        gmt_dim_feedforward=512,
        gmt_transformer_dropout=0.1,

        # Hierarchical prototypes + cross-attn
        use_multi_level_proto=True,
        separate_protos_for_each_layer=True,
        use_cross_attention=True,
        multi_step_cross_attn=True,
        enable_multi_round_attn=True,
        multi_round_steps=2,
        cross_modal_update_scale=1.0,
        graph_to_text_update_scale=None,
        text_to_graph_update_scale=None,
        enable_cross_modal_residual_gate=False,
        cross_modal_gate_init=0.2,
        enable_cross_modal_layernorm=False,
        cross_attention_granularity="pooled",
        strict_token_cross_attention=False,

        # gating across GNN layers
        enable_gating=True,
        # multi-layer supervision
        enable_multilayer_supervision=True,
        layer_classif_weights=None,
        regression_head_type="linear",
        regression_head_hidden_dim=128,
        regression_head_dropout=0.1,
        enable_prediction_mixture_head=False,
        mixture_gate_hidden_dim=128,
        mixture_gate_init=0.2,
        enable_prediction_feature_gate=False,
        prediction_feature_gate_hidden_dim=128,
        prediction_feature_gate_init=0.5,
        detach_cross_modal_for_prediction=False,
        enable_graph_anchored_text_correction=False,
        text_correction_hidden_dim=128,
        text_correction_dropout=0.1,
        enable_learnable_layer_aggregation=True,
        enable_descriptor_auxiliary_loss=False,
        descriptor_aux_dim=0,
        descriptor_aux_hidden_dim=128,
        descriptor_aux_dropout=0.1,
        descriptor_aux_source="last",
        enable_descriptor_fusion_branch=False,
        descriptor_fusion_dim=0,
        descriptor_fusion_hidden_dim=128,
        descriptor_fusion_dropout=0.1,
        descriptor_fusion_mode="correction",
        descriptor_fusion_gate_init=0.2,
        descriptor_fusion_scale=1.0,
        descriptor_fusion_max_correction=0.0,
        enable_uncertainty_loss_weighting=False,
        uncertainty_loss_init=0.0,
        enable_value_aware_regression_prototypes=False,
        num_value_bins=5,
        num_proto_per_bin=3,
        value_proto_temperature=0.1,
        # cross-layer consistency
        enable_cross_layer_consistency=True,
        cross_layer_alpha=0.01,

        # prototype merging
        enable_proto_merging=True,
        # if True => merges only if both graph & text are close, for multi-modal synergy
        multi_modal_union_merge=True,
        # cross-modal alignment
        enable_modal_proto_alignment=True,
        proto_alignment_alpha=0.01,

        # advanced alignment
        enable_sparsify_proto_alignment=False,
        proto_top_k=5,
        enable_OT_alignment=False,  # Hungarian matching if scipy available

        # Basic contrastive
        enable_contrastive_loss=True,
        contrastive_alpha=0.01,
        temperature=0.07,

        # New local top-k selection during inference
        enable_local_topk_inference=False,
        local_topk_k=5,

        # Fine-grained contrastive
        enable_finegrained_contrastive=False,
        finegrained_contrastive_alpha=0.01,

        # Paper objectives (Eq.20/25/26/29)
        ablation_mode: str = "full",
        concat_fusion_ablation: bool = False,
        enable_paper_objectives: bool = True
    ):
        super().__init__()
        self.token_cache = None
        self.atom_scale = 0.0
        self.structural_prototype = None
        
        # Task type validation and parameter setting
        self.task_type = task_type.lower()
        assert self.task_type in ["classification", "regression"], \
            f"task_type must be 'classification' or 'regression', got {task_type}"
            
        if self.task_type == "classification":
            assert num_classes is not None, "num_classes must be provided for classification tasks"
            self.num_classes = num_classes
            self.num_targets = num_classes  # Compatibility
            self.num_proto_per_class = num_proto_per_class
            self.total_prototypes = num_classes * num_proto_per_class
            self.output_dim = num_classes
            self.use_discrete_prototypes = True
        elif self.task_type == "regression":
            # Paper setting (Appendix A.4): regression keeps a prototype space but uses a continuous scalar head.
            # We set C=1 and N=num_proto_per_class (or legacy num_prototypes).
            #
            # Notes:
            # - The paper does NOT discretize y into bins; therefore value_range / similarity_tolerance are optional
            #   and kept only for backward-compat (they are unused by the paper losses).

            # Output dimension (scalar regression by default)
            self.num_targets = int(num_targets) if num_targets is not None else 1
            self.output_dim = self.num_targets

            # Prototype count: prefer paper-style `num_proto_per_class`; fall back to legacy `num_prototypes`.
            if num_prototypes is not None:
                n_proto = int(num_prototypes)
            else:
                n_proto = int(num_proto_per_class) if num_proto_per_class is not None else 50

            self.num_prototypes = n_proto
            self.total_prototypes = n_proto

            # Prototype space: C=1, N=n_proto
            self.num_classes = 1
            self.num_proto_per_class = n_proto

            # Backward-compat fields (unused by paper regression objectives)
            self.value_range = value_range
            self.similarity_tolerance = similarity_tolerance
            self.use_discrete_prototypes = False

        self.gnn_type = gnn_type.lower()

        self.device = device
        self.gnn_hidden_dims = gnn_hidden_dims
        self.text_hidden_dim = text_hidden_dim
        self.text_num_layers = text_num_layers
        self.ablation_mode = str(ablation_mode).lower() if ablation_mode is not None else "full"
        if self.ablation_mode not in {"full", "graph_only", "text_only"}:
            raise ValueError(f"Unknown ablation_mode: {ablation_mode}")
        self.concat_fusion_ablation = bool(concat_fusion_ablation)
        if self.concat_fusion_ablation:
            print("[INFO] Fusion ablation active: concat")

        # Text embedding projection (for high-dim upstream embeddings such as SciBERT)
        self.enable_text_input_projection = enable_text_input_projection
        self.text_input_projection_dim = text_input_projection_dim
        
        # Layer interaction configuration
        self.interaction_mode = interaction_mode
        self.interaction_layers = interaction_layers if interaction_layers is not None else list(range(len(gnn_hidden_dims)))
        self.text_interaction_mapping = text_interaction_mapping
        self.custom_mapping = custom_mapping if custom_mapping is not None else {}
        
        # GNN-specific parameters
        self.gat_heads = gat_heads
        self.gat_concat = gat_concat
        self.gat_dropout = gat_dropout
        self.gmt_num_heads = gmt_num_heads
        self.gmt_dim_feedforward = gmt_dim_feedforward
        self.gmt_transformer_dropout = gmt_transformer_dropout
        
        self.use_unified_prototypes = use_unified_prototypes
        self.local_use_unified = use_unified_prototypes
        self.fusion_hidden_dim = fusion_hidden_dim if fusion_hidden_dim is not None else max(gnn_hidden_dims[-1], text_hidden_dim)
        
        # Alignment unified prototypes configuration
        self.use_alignment_unified_prototypes = use_alignment_unified_prototypes
        self.local_use_alignment_unified = use_alignment_unified_prototypes
        self.alignment_hidden_dim = alignment_hidden_dim if alignment_hidden_dim is not None else max(gnn_hidden_dims[-1], text_hidden_dim)
        self.enable_inter_class_contrastive = enable_inter_class_contrastive
        self.local_enable_inter_class_contrastive = enable_inter_class_contrastive

        self.use_multi_level_proto = use_multi_level_proto
        self.separate_protos_for_each_layer = separate_protos_for_each_layer

        self.use_cross_attention = use_cross_attention
        self.local_use_cross_attention = use_cross_attention
        self.multi_step_cross_attn = multi_step_cross_attn
        self.enable_multi_round_attn = enable_multi_round_attn
        self.multi_round_steps = multi_round_steps
        self.cross_modal_update_scale = float(cross_modal_update_scale)
        self.graph_to_text_update_scale = (
            float(graph_to_text_update_scale)
            if graph_to_text_update_scale is not None
            else float(cross_modal_update_scale)
        )
        self.text_to_graph_update_scale = (
            float(text_to_graph_update_scale)
            if text_to_graph_update_scale is not None
            else float(cross_modal_update_scale)
        )
        self.enable_cross_modal_residual_gate = bool(enable_cross_modal_residual_gate)
        self.cross_modal_gate_init = float(cross_modal_gate_init)
        self.enable_cross_modal_layernorm = bool(enable_cross_modal_layernorm)
        self.cross_attention_granularity = str(cross_attention_granularity or "pooled").strip().lower()
        if self.cross_attention_granularity in {"token", "tokens", "node", "nodes", "normal"}:
            self.cross_attention_granularity = "token"
        elif self.cross_attention_granularity not in {"pooled", "vector", "global"}:
            raise ValueError(
                "cross_attention_granularity must be 'pooled' or 'token', "
                f"got {cross_attention_granularity!r}"
            )
        if self.cross_attention_granularity in {"vector", "global"}:
            self.cross_attention_granularity = "pooled"
        self.strict_token_cross_attention = bool(strict_token_cross_attention)
        if self.cross_attention_granularity == "token":
            print("[INFO] Cross-attention ablation active: token/node-level")

        self.enable_gating = enable_gating
        self.enable_multilayer_supervision = enable_multilayer_supervision
        self.layer_classif_weights = layer_classif_weights
        self.regression_head_type = str(regression_head_type or "linear").lower()
        self.regression_head_hidden_dim = int(regression_head_hidden_dim)
        self.regression_head_dropout = float(regression_head_dropout)
        self.enable_prediction_mixture_head = bool(enable_prediction_mixture_head)
        self.mixture_gate_hidden_dim = int(mixture_gate_hidden_dim)
        self.mixture_gate_init = float(mixture_gate_init)
        self.enable_prediction_feature_gate = bool(enable_prediction_feature_gate)
        self.prediction_feature_gate_hidden_dim = int(prediction_feature_gate_hidden_dim)
        self.prediction_feature_gate_init = float(prediction_feature_gate_init)
        self.detach_cross_modal_for_prediction = bool(detach_cross_modal_for_prediction)
        self.enable_graph_anchored_text_correction = bool(enable_graph_anchored_text_correction)
        self.text_correction_hidden_dim = int(text_correction_hidden_dim)
        self.text_correction_dropout = float(text_correction_dropout)
        if enable_multilayer_supervision and (not enable_learnable_layer_aggregation or layer_classif_weights is not None):
            raise ValueError("Multilayer prediction now requires learnable softmax aggregation; remove fixed layer weights")
        self.enable_learnable_layer_aggregation = True
        self.enable_descriptor_auxiliary_loss = bool(enable_descriptor_auxiliary_loss) and self.ablation_mode == "full"
        self.descriptor_aux_dim = max(0, int(descriptor_aux_dim or 0))
        self.descriptor_aux_hidden_dim = max(1, int(descriptor_aux_hidden_dim))
        self.descriptor_aux_dropout = float(descriptor_aux_dropout)
        self.descriptor_aux_source = str(descriptor_aux_source or "last").strip().lower()
        self.enable_descriptor_fusion_branch = bool(enable_descriptor_fusion_branch) and self.ablation_mode == "full"
        self.descriptor_fusion_dim = max(0, int(descriptor_fusion_dim or 0))
        self.descriptor_fusion_hidden_dim = max(1, int(descriptor_fusion_hidden_dim))
        self.descriptor_fusion_dropout = float(descriptor_fusion_dropout)
        self.descriptor_fusion_mode = str(descriptor_fusion_mode or "correction").strip().lower()
        self.descriptor_fusion_gate_init = float(descriptor_fusion_gate_init)
        self.descriptor_fusion_scale = float(descriptor_fusion_scale)
        self.descriptor_fusion_max_correction = max(0.0, float(descriptor_fusion_max_correction or 0.0))
        self.enable_uncertainty_loss_weighting = bool(enable_uncertainty_loss_weighting)
        if self.enable_uncertainty_loss_weighting:
            init = float(uncertainty_loss_init)
            self.pred_loss_log_var = nn.Parameter(torch.tensor(init, dtype=torch.float32))
            self.align_loss_log_var = nn.Parameter(torch.tensor(init, dtype=torch.float32))
            self.proto_loss_log_var = nn.Parameter(torch.tensor(init, dtype=torch.float32))
        self.enable_value_aware_regression_prototypes = bool(enable_value_aware_regression_prototypes)
        self.num_value_bins = int(num_value_bins)
        self.num_proto_per_bin = int(num_proto_per_bin)
        self.value_proto_temperature = float(value_proto_temperature)
        self.enable_cross_layer_consistency = enable_cross_layer_consistency
        self.cross_layer_alpha = cross_layer_alpha

        self.enable_proto_merging = enable_proto_merging
        self.multi_modal_union_merge = multi_modal_union_merge

        self.enable_modal_proto_alignment = enable_modal_proto_alignment
        self.local_enable_modal_proto_alignment = enable_modal_proto_alignment
        self.proto_alignment_alpha = proto_alignment_alpha
        self.enable_sparsify_proto_alignment = enable_sparsify_proto_alignment
        self.proto_top_k = proto_top_k
        self.enable_OT_alignment = enable_OT_alignment

        self.enable_contrastive_loss = enable_contrastive_loss
        self.contrastive_alpha = contrastive_alpha
        self.temperature = temperature

        self.enable_local_topk_inference = enable_local_topk_inference
        self.local_topk_k = local_topk_k

        self.enable_finegrained_contrastive = enable_finegrained_contrastive
        self.finegrained_contrastive_alpha = finegrained_contrastive_alpha

        # Paper objectives
        self.enable_paper_objectives = bool(enable_paper_objectives) and self.ablation_mode == "full"

        # Build GNN layers / encoder
        self.molmcl_encoder = None
        self.molmcl_layer_projs = None
        self.molmcl_layer_map = None

        if str(self.gnn_type).lower().startswith("molmcl"):
            if MolMCLGraphEncoder is None:
                raise ImportError("MolMCLGraphEncoder import failed. Please check models/molmcl_graph_encoder.py")
            # Resolve feature dims for MolMCL backbone (default: use current gnn_input_dim)
            _atom_dim = int(molmcl_atom_feat_dim) if molmcl_atom_feat_dim is not None else int(gnn_input_dim)
            _bond_dim = int(molmcl_bond_feat_dim) if molmcl_bond_feat_dim is not None else None

            self.molmcl_encoder = MolMCLGraphEncoder(
                num_layer=int(molmcl_num_layer),
                emb_dim=int(molmcl_emb_dim),
                atom_feat_dim=_atom_dim,
                bond_feat_dim=_bond_dim,
                drop_ratio=float(dropout),
                use_prompt=bool(molmcl_use_prompt),
                aggr_head=int(molmcl_aggr_head),
                temperature=float(molmcl_temperature),
                act=str(molmcl_act),
                normalize=bool(molmcl_normalize),
            )

            # load pretrained if provided
            if molmcl_checkpoint:
                try:
                    self.molmcl_encoder.load_pretrained(molmcl_checkpoint, map_location=device, strict=False)
                    print(f"[INFO] Loaded MolMCL checkpoint: {molmcl_checkpoint}")
                except Exception as e:
                    print(f"[WARN] Failed to load MolMCL checkpoint '{molmcl_checkpoint}': {e}")
            else:
                print("[WARN] gnn_type=molmcl but molmcl_checkpoint is None. Using randomly initialized MolMCL encoder.")

            # optionally freeze prompt-guided aggregation heads (paper: frozen during prompt-weight finetune)
            if bool(molmcl_freeze_aggr):
                try:
                    self.molmcl_encoder.freeze_aggr_module()
                except Exception:
                    pass

            # Projection from MolMCL emb_dim -> per-layer hidden dim used by the rest of this model
            self.molmcl_layer_projs = nn.ModuleList()
            for dim in gnn_hidden_dims:
                if int(dim) == int(molmcl_emb_dim):
                    self.molmcl_layer_projs.append(nn.Identity())
                else:
                    self.molmcl_layer_projs.append(nn.Linear(int(molmcl_emb_dim), int(dim)))

            # Map target layers (this model) to source layers (MolMCL backbone)
            # molmcl returns per-layer reps for each conv layer (length = molmcl_num_layer)
            src_L = int(molmcl_num_layer)
            tgt_L = len(gnn_hidden_dims)
            if tgt_L <= 1:
                self.molmcl_layer_map = [src_L - 1]
            else:
                # evenly spaced indices in [0, src_L-1]
                self.molmcl_layer_map = [int(round(i * (src_L - 1) / (tgt_L - 1))) for i in range(tgt_L)]

            # Dummy ModuleList to keep len(self.gnn_layers) consistent with existing code paths
            self.gnn_layers = nn.ModuleList([nn.Identity() for _ in gnn_hidden_dims])
        else:
            self.gnn_layers = self._build_gnn_layers(gnn_input_dim, gnn_hidden_dims)
        
        # Validate and setup interaction configuration
        self._validate_and_setup_interaction_config()
        
        # Initialize other components
        self._initialize_components(
            gnn_hidden_dims,
            text_input_dim,
            text_hidden_dim,
            num_heads,
            dropout,
            text_num_layers,
            enable_text_input_projection=self.enable_text_input_projection,
            text_input_projection_dim=self.text_input_projection_dim,
        )
        
        # Initialize fusion components for unified prototypes
        if self.use_unified_prototypes:
            self._initialize_fusion_components(gnn_hidden_dims, text_hidden_dim)
            
        # Initialize alignment unified prototypes components
        if self.local_use_alignment_unified:
            self._initialize_alignment_unified_components(gnn_hidden_dims, text_hidden_dim)

    def _build_gnn_layers(self, gnn_input_dim, gnn_hidden_dims):
        layers = nn.ModuleList()
        in_dim = gnn_input_dim
        
        for i, dim in enumerate(gnn_hidden_dims):
            if self.gnn_type == "gin":
                conv = GINConv(
                    nn.Sequential(
                        nn.Linear(in_dim, dim, bias=False),
                        nn.ReLU(),
                        nn.Linear(dim, dim, bias=False),
                        nn.ReLU(),
                        SafeBatchNorm1d(dim)
                    ),
                    train_eps=False
                )
            elif self.gnn_type == "gcn":
                conv = GCNConv(in_dim, dim)
            elif self.gnn_type == "gat":
                heads = self.gat_heads
                concat = self.gat_concat and i < len(gnn_hidden_dims) - 1
                out_channels = dim // heads if concat else dim
                conv = GATConv(
                    in_dim, out_channels, 
                    heads=heads, 
                    concat=concat,
                    dropout=self.gat_dropout
                )
            elif self.gnn_type == "gmt":
                conv = TransformerConv(
                    in_dim, dim,
                    heads=self.gmt_num_heads,
                    dropout=self.gmt_transformer_dropout,
                    concat=False  
                )
            else:
                raise ValueError(f"Unsupported GNN type: {self.gnn_type}")
            
            layers.append(conv)
            in_dim = dim
            
        return layers
    
    def _validate_and_setup_interaction_config(self):
        num_gnn_layers = len(self.gnn_hidden_dims)
        
        if self.interaction_layers:
            self.interaction_layers = [i for i in self.interaction_layers if 0 <= i < num_gnn_layers]
            if not self.interaction_layers:
                print(f"[WARNING] All specified interaction layers are out of range, using default configuration")
                self.interaction_layers = list(range(num_gnn_layers))
        
        if self.interaction_mode == "all_layers":
            self.active_interaction_layers = list(range(num_gnn_layers))
        elif self.interaction_mode == "specified_layers":
            self.active_interaction_layers = self.interaction_layers.copy()
        elif self.interaction_mode == "skip_layers":
            self.active_interaction_layers = [i for i in range(num_gnn_layers) if i not in self.interaction_layers]
        else:
            print(f"[WARNING] Unknown interaction mode: {self.interaction_mode}, using default all_layers")
            self.active_interaction_layers = list(range(num_gnn_layers))
        
        self.layer_mapping = {}
        for gnn_layer_idx in range(num_gnn_layers):
            if self.text_interaction_mapping == "sequential":
                text_layer_idx = min(gnn_layer_idx, self.text_num_layers - 1)
            elif self.text_interaction_mapping == "last_text":
                text_layer_idx = self.text_num_layers - 1
            elif self.text_interaction_mapping == "custom":
                text_layer_idx = self.custom_mapping.get(gnn_layer_idx, self.text_num_layers - 1)
                text_layer_idx = min(text_layer_idx, self.text_num_layers - 1)
            else:
                text_layer_idx = min(gnn_layer_idx, self.text_num_layers - 1)
            
            self.layer_mapping[gnn_layer_idx] = text_layer_idx
        
        print(f"[INFO] Interaction mode: {self.interaction_mode}")
        print(f"[INFO] Active interaction layers: {self.active_interaction_layers}")
        print(f"[INFO] Layer mapping: {self.layer_mapping}")
    
    def _should_interact_at_layer(self, layer_idx):
        return layer_idx in self.active_interaction_layers

    def _initialize_components(
        self,
        gnn_hidden_dims,
        text_input_dim,
        text_hidden_dim,
        num_heads,
        dropout,
        text_num_layers,
        enable_text_input_projection: bool = True,
        text_input_projection_dim: int = 256,
    ):
        # gating
        if self.enable_gating:
            self.gate_params = nn.ParameterList()
            for _ in range(len(gnn_hidden_dims) - 1):
                p = nn.Parameter(torch.tensor([0.5]), requires_grad=True)
                self.gate_params.append(p)

        # Build multi-layer text encoders
        # Optional learnable projection: e.g., SciBERT 768 -> 256
        if enable_text_input_projection and text_input_dim != text_input_projection_dim:
            self.text_input_proj = nn.Linear(text_input_dim, text_input_projection_dim)
            effective_text_input_dim = text_input_projection_dim
        else:
            self.text_input_proj = nn.Identity()
            effective_text_input_dim = text_input_dim

        self.text_fc_in = nn.Linear(effective_text_input_dim, text_hidden_dim)
        self.text_encoders = nn.ModuleList()
        for _ in range(text_num_layers):
            layer_i = TransformerEncoderLayer(
                d_model=text_hidden_dim,
                nhead=num_heads,
                dim_feedforward=4 * text_hidden_dim,
                dropout=dropout,
                batch_first=True,
                activation="relu"
            )
            self.text_encoders.append(TransformerEncoder(layer_i, num_layers=1))

        # Build cross-attn modules
        self.graph_to_text_attn_layers = nn.ModuleList()
        self.text_to_graph_attn_layers = nn.ModuleList()
        self.graph_proj_for_text = nn.ModuleList()
        self.text_proj_for_graph = nn.ModuleList()
        self.graph_to_text_gate_logits = nn.ParameterList()
        self.text_to_graph_gate_logits = nn.ParameterList()
        self.graph_cross_modal_norms = nn.ModuleList()
        self.text_cross_modal_norms = nn.ModuleList()

        for layer_i, dim in enumerate(gnn_hidden_dims):
            self.graph_to_text_attn_layers.append(
                MultiheadAttention(embed_dim=text_hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
            )
            self.text_to_graph_attn_layers.append(
                MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
            )
            self.graph_proj_for_text.append(nn.Linear(dim, text_hidden_dim, bias=False))
            self.text_proj_for_graph.append(nn.Linear(text_hidden_dim, dim, bias=False))
            self.graph_cross_modal_norms.append(nn.LayerNorm(dim))
            self.text_cross_modal_norms.append(nn.LayerNorm(text_hidden_dim))
            gate_init = min(max(self.cross_modal_gate_init, 1e-4), 1.0 - 1e-4)
            gate_logit = torch.logit(torch.tensor(gate_init, dtype=torch.float32))
            self.graph_to_text_gate_logits.append(nn.Parameter(gate_logit.clone()))
            self.text_to_graph_gate_logits.append(nn.Parameter(gate_logit.clone()))

        # Build hierarchical prototypes
        self.epsilon = 1e-4

        if self.local_use_alignment_unified:
            self.graph_proto_vectors_list = None
            self.graph_proto_vectors = None
            self.graph_proto_class_identity_list = None
            self.text_proto_vectors_list = None
            self.text_proto_vectors = None
            self.text_proto_class_identity_list = None
        elif not self.use_unified_prototypes:
            # Graph prototypes
            if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                self.graph_proto_vectors_list = nn.ParameterList()
                self.graph_proto_class_identity_list = []
                for i, dim in enumerate(gnn_hidden_dims):
                    shape_i = (self.num_classes * self.num_proto_per_class, dim)
                    p_i = nn.Parameter(torch.randn(shape_i), requires_grad=True)
                    self.graph_proto_vectors_list.append(p_i)
                    # class identity
                    proto_id_i = torch.zeros(shape_i[0], self.num_classes)
                    for j in range(shape_i[0]):
                        proto_id_i[j, j // self.num_proto_per_class] = 1
                    self.graph_proto_class_identity_list.append(proto_id_i)
                # Single-level graph_proto_vectors is not used if multi-level
                self.graph_proto_vectors = None
            else:
                # single-level
                final_dim = gnn_hidden_dims[-1]
                self.graph_proto_shape = (self.num_classes * self.num_proto_per_class, final_dim)
                self.graph_proto_vectors = nn.Parameter(torch.randn(self.graph_proto_shape), requires_grad=True)
                self.num_prototypes = self.graph_proto_shape[0]
                self.graph_proto_class_identity = torch.zeros(self.num_prototypes, self.num_classes)
                for j in range(self.num_prototypes):
                    self.graph_proto_class_identity[j, j // self.num_proto_per_class] = 1
                # multi-level lists are None
                self.graph_proto_vectors_list = None
                self.graph_proto_class_identity_list = None

            # Text prototypes
            if self.local_enable_modal_proto_alignment:
                if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                    self.text_proto_vectors_list = nn.ParameterList()
                    self.text_proto_class_identity_list = []
                    for i in range(text_num_layers):
                        shape_t = (self.num_classes * self.num_proto_per_class, text_hidden_dim)
                        p_t = nn.Parameter(torch.randn(shape_t), requires_grad=True)
                        self.text_proto_vectors_list.append(p_t)
                        proto_id_t = torch.zeros(shape_t[0], self.num_classes)
                        for j in range(shape_t[0]):
                            proto_id_t[j, j // self.num_proto_per_class] = 1
                        self.text_proto_class_identity_list.append(proto_id_t)
                    # single-level text_proto_vectors not used in this scenario
                    self.text_proto_vectors = None
                else:
                    self.text_proto_shape = (self.num_classes * self.num_proto_per_class, text_hidden_dim)
                    self.text_proto_vectors = nn.Parameter(torch.randn(self.text_proto_shape), requires_grad=True)
                    self.text_num_prototypes = self.text_proto_shape[0]
                    self.text_proto_class_identity = torch.zeros(self.text_num_prototypes, self.num_classes)
                    for j in range(self.text_num_prototypes):
                        self.text_proto_class_identity[j, j // self.num_proto_per_class] = 1
                    # multi-level list is None
                    self.text_proto_vectors_list = None
                    self.text_proto_class_identity_list = None
            else:
                self.text_proto_vectors_list = None
                self.text_proto_vectors = None
        else:
            self.graph_proto_vectors_list = None
            self.graph_proto_vectors = None
            self.graph_proto_class_identity_list = None
            self.text_proto_vectors_list = None
            self.text_proto_vectors = None
            self.text_proto_class_identity_list = None

        # Concat-fusion ablation projections (graph||text -> graph dim / fusion dim)
        self.concat_to_hidden = nn.ModuleList()
        self.concat_to_fusion = nn.ModuleList()
        for dim in gnn_hidden_dims:
            self.concat_to_hidden.append(nn.Linear(dim + text_hidden_dim, dim, bias=False))
            self.concat_to_fusion.append(nn.Linear(dim + text_hidden_dim, self.fusion_hidden_dim, bias=False))

        # Build layer classifiers for multi-layer supervision
        self.layer_classifiers = nn.ModuleList()
        self.graph_branch_classifiers = nn.ModuleList()
        self.mixture_gate_layers = nn.ModuleList()
        self.prediction_feature_gate_layers = nn.ModuleList()
        self.text_correction_text_projs = nn.ModuleList()
        self.text_correction_heads = nn.ModuleList()
        for layer_i, dim in enumerate(gnn_hidden_dims):
            if self.task_type == "regression" and self.regression_head_type in {"mlp", "nonlinear"}:
                hidden_dim = max(1, int(self.regression_head_hidden_dim))
                self.layer_classifiers.append(nn.Sequential(
                    nn.Linear(dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(p=self.regression_head_dropout),
                    nn.Linear(hidden_dim, self.output_dim),
                ))
            else:
                self.layer_classifiers.append(nn.Linear(dim, self.output_dim))
            if self.task_type == "regression" and self.regression_head_type in {"mlp", "nonlinear"}:
                hidden_dim = max(1, int(self.regression_head_hidden_dim))
                self.graph_branch_classifiers.append(nn.Sequential(
                    nn.Linear(dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(p=self.regression_head_dropout),
                    nn.Linear(hidden_dim, self.output_dim),
                ))
            else:
                self.graph_branch_classifiers.append(nn.Linear(dim, self.output_dim))
            gate_hidden = max(1, int(self.mixture_gate_hidden_dim))
            gate_layer = nn.Sequential(
                nn.Linear(dim + text_hidden_dim, gate_hidden),
                nn.ReLU(),
                nn.Linear(gate_hidden, self.output_dim),
                nn.Sigmoid(),
            )
            gate_init = min(max(self.mixture_gate_init, 1e-4), 1.0 - 1e-4)
            nn.init.constant_(gate_layer[-2].bias, float(torch.logit(torch.tensor(gate_init))))
            self.mixture_gate_layers.append(gate_layer)
            feature_gate_hidden = max(1, int(self.prediction_feature_gate_hidden_dim))
            feature_gate_layer = nn.Sequential(
                nn.Linear(dim * 2 + text_hidden_dim, feature_gate_hidden),
                nn.ReLU(),
                nn.Linear(feature_gate_hidden, 1),
                nn.Sigmoid(),
            )
            feature_gate_init = min(max(self.prediction_feature_gate_init, 1e-4), 1.0 - 1e-4)
            nn.init.constant_(feature_gate_layer[-2].bias, float(torch.logit(torch.tensor(feature_gate_init))))
            self.prediction_feature_gate_layers.append(feature_gate_layer)
            if int(text_hidden_dim) == int(dim):
                self.text_correction_text_projs.append(nn.Identity())
            else:
                self.text_correction_text_projs.append(nn.Linear(text_hidden_dim, dim, bias=False))
            correction_hidden = max(1, int(self.text_correction_hidden_dim))
            correction_head = nn.Sequential(
                nn.Linear(dim * 3, correction_hidden),
                nn.ReLU(),
                nn.Dropout(p=self.text_correction_dropout),
                nn.Linear(correction_hidden, self.output_dim),
            )
            nn.init.zeros_(correction_head[-1].weight)
            nn.init.zeros_(correction_head[-1].bias)
            self.text_correction_heads.append(correction_head)

        if self.task_type == "regression" and self.enable_value_aware_regression_prototypes:
            n_bins = max(2, int(self.num_value_bins))
            n_proto = max(1, int(self.num_proto_per_bin))
            proto_dim = int(gnn_hidden_dims[-1])
            self.value_proto_vectors = nn.Parameter(torch.randn(n_bins, n_proto, proto_dim) * 0.02)
        if self.enable_learnable_layer_aggregation:
            self.layer_aggregation_logits = nn.Parameter(torch.zeros(len(gnn_hidden_dims), dtype=torch.float32))
        if self.enable_descriptor_auxiliary_loss and self.descriptor_aux_dim > 0:
            self.descriptor_aux_head = nn.Sequential(
                nn.Linear(int(gnn_hidden_dims[-1]), self.descriptor_aux_hidden_dim),
                nn.ReLU(),
                nn.Dropout(p=self.descriptor_aux_dropout),
                nn.Linear(self.descriptor_aux_hidden_dim, self.descriptor_aux_dim),
            )
        else:
            self.descriptor_aux_head = None
        if self.enable_descriptor_fusion_branch and self.descriptor_fusion_dim > 0:
            desc_hidden = max(1, int(self.descriptor_fusion_hidden_dim))
            graph_dim = int(gnn_hidden_dims[-1])
            self.descriptor_fusion_encoder = nn.Sequential(
                nn.Linear(self.descriptor_fusion_dim, desc_hidden),
                nn.ReLU(),
                nn.Dropout(p=self.descriptor_fusion_dropout),
                nn.Linear(desc_hidden, desc_hidden),
                nn.ReLU(),
            )
            self.descriptor_fusion_head = nn.Linear(desc_hidden, self.output_dim)
            self.descriptor_fusion_context_head = nn.Sequential(
                nn.Linear(graph_dim + desc_hidden, desc_hidden),
                nn.ReLU(),
                nn.Dropout(p=self.descriptor_fusion_dropout),
                nn.Linear(desc_hidden, self.output_dim),
            )
            self.descriptor_fusion_gate = nn.Sequential(
                nn.Linear(graph_dim + desc_hidden, desc_hidden),
                nn.ReLU(),
                nn.Linear(desc_hidden, self.output_dim),
                nn.Sigmoid(),
            )
            gate_init = min(max(float(self.descriptor_fusion_gate_init), 1e-4), 1.0 - 1e-4)
            nn.init.constant_(self.descriptor_fusion_gate[-2].bias, float(torch.logit(torch.tensor(gate_init))))
            if self.descriptor_fusion_mode in {"correction", "residual", "delta"}:
                nn.init.zeros_(self.descriptor_fusion_head.weight)
                nn.init.zeros_(self.descriptor_fusion_head.bias)
            if self.descriptor_fusion_mode in {"contextual_correction", "context_correction", "conditional_correction"}:
                nn.init.zeros_(self.descriptor_fusion_context_head[-1].weight)
                nn.init.zeros_(self.descriptor_fusion_context_head[-1].bias)
        else:
            self.descriptor_fusion_encoder = None
            self.descriptor_fusion_head = None
            self.descriptor_fusion_context_head = None
            self.descriptor_fusion_gate = None

        # Basic MSE for cross-layer consistency
        self.mse_loss = nn.MSELoss()
        self.consistency_mse = nn.MSELoss()
    
    def _initialize_fusion_components(self, gnn_hidden_dims, text_hidden_dim):

        self.graph_to_fusion = nn.ModuleList()
        self.text_to_fusion = nn.ModuleList()
        
        if self.use_multi_level_proto and self.separate_protos_for_each_layer:
            for i, gnn_dim in enumerate(gnn_hidden_dims):
                self.graph_to_fusion.append(nn.Linear(gnn_dim, self.fusion_hidden_dim, bias=False))
                self.text_to_fusion.append(nn.Linear(text_hidden_dim, self.fusion_hidden_dim, bias=False))
        else:
            self.graph_to_fusion.append(nn.Linear(gnn_hidden_dims[-1], self.fusion_hidden_dim, bias=False))
            self.text_to_fusion.append(nn.Linear(text_hidden_dim, self.fusion_hidden_dim, bias=False))
        

        if self.use_multi_level_proto and self.separate_protos_for_each_layer:
            self.unified_proto_vectors_list = nn.ParameterList()
            self.unified_proto_class_identity_list = []
            for i in range(len(gnn_hidden_dims)):
                shape_i = (self.num_classes * self.num_proto_per_class, self.fusion_hidden_dim)
                p_i = nn.Parameter(torch.randn(shape_i), requires_grad=True)
                self.unified_proto_vectors_list.append(p_i)
                # class identity
                proto_id_i = torch.zeros(shape_i[0], self.num_classes)
                for j in range(shape_i[0]):
                    proto_id_i[j, j // self.num_proto_per_class] = 1
                self.unified_proto_class_identity_list.append(proto_id_i)
        else:
            self.unified_proto_shape = (self.num_classes * self.num_proto_per_class, self.fusion_hidden_dim)
            self.unified_proto_vectors = nn.Parameter(torch.randn(self.unified_proto_shape), requires_grad=True)
            self.unified_num_prototypes = self.unified_proto_shape[0]
            self.unified_proto_class_identity = torch.zeros(self.unified_num_prototypes, self.num_classes)
            for j in range(self.unified_num_prototypes):
                self.unified_proto_class_identity[j, j // self.num_proto_per_class] = 1
    
    def _initialize_alignment_unified_components(self, gnn_hidden_dims, text_hidden_dim):
        if self.use_multi_level_proto and self.separate_protos_for_each_layer:
            self.graph_to_alignment = nn.ModuleList()
            self.text_to_alignment = nn.ModuleList()
            for i, gnn_dim in enumerate(gnn_hidden_dims):
                self.graph_to_alignment.append(nn.Linear(gnn_dim, self.alignment_hidden_dim, bias=False))
                self.text_to_alignment.append(nn.Linear(text_hidden_dim, self.alignment_hidden_dim, bias=False))
        else:
            self.graph_to_alignment = nn.Linear(gnn_hidden_dims[-1], self.alignment_hidden_dim, bias=False)
            self.text_to_alignment = nn.Linear(text_hidden_dim, self.alignment_hidden_dim, bias=False)
            
        if self.use_multi_level_proto and self.separate_protos_for_each_layer:
            self.aligned_unified_proto_vectors_list = nn.ParameterList()
            self.aligned_unified_proto_class_identity_list = []
            for i in range(len(gnn_hidden_dims)):
                shape_i = (self.num_classes * self.num_proto_per_class, self.alignment_hidden_dim)
                p_i = nn.Parameter(torch.randn(shape_i), requires_grad=True)
                self.aligned_unified_proto_vectors_list.append(p_i)
                proto_id_i = self._create_prototype_class_identity(shape_i[0], self.num_classes)
                self.aligned_unified_proto_class_identity_list.append(proto_id_i)
        else:
            self.aligned_unified_proto_shape = (self.num_classes * self.num_proto_per_class, self.alignment_hidden_dim)
            self.aligned_unified_proto_vectors = nn.Parameter(torch.randn(self.aligned_unified_proto_shape), requires_grad=True)
            self.aligned_unified_proto_class_identity = self._create_prototype_class_identity(
                self.aligned_unified_proto_shape[0], self.num_classes)

    def _create_regression_prototype_centers(self):
        min_val, max_val = self.value_range
        
        self.value_ranges = torch.linspace(min_val, max_val, self.num_prototypes + 1)
        
        self.prototype_centers = (self.value_ranges[:-1] + self.value_ranges[1:]) / 2
        
        self.regression_proto_identity = torch.zeros(self.num_prototypes, self.num_prototypes)
        for i in range(self.num_prototypes):
            self.regression_proto_identity[i, i] = 1  
            
    def _assign_targets_to_prototypes(self, targets):
        if self.task_type == "classification":
            return targets.long()  
            
        targets = targets.to(self.device)
        prototype_centers = self.prototype_centers.to(self.device)
        
        distances = torch.abs(targets.unsqueeze(1) - prototype_centers.unsqueeze(0))  # [B, num_prototypes]
        
        closest_proto_indices = torch.argmin(distances, dim=1)  # [B]
        
        return closest_proto_indices
        
    def _compute_target_similarity_mask(self, targets):
        if self.task_type == "classification":
            return (targets.unsqueeze(0) == targets.unsqueeze(1))
        else:
            targets = targets.to(self.device)
            diff_matrix = torch.abs(targets.unsqueeze(0) - targets.unsqueeze(1))
            return diff_matrix < self.similarity_tolerance

    def _create_prototype_class_identity(self, num_prototypes, output_classes):
        """Create a (P, C) one-hot identity for prototypes.

        Paper setting:
          - classification: each prototype j belongs to class j // num_proto_per_class
          - regression: C=1, so every prototype belongs to class 0

        This helper is used by some prototype modules (e.g., aligned-unified prototypes).
        """
        proto_identity = torch.zeros(int(num_prototypes), int(output_classes))
        if int(output_classes) <= 0 or int(num_prototypes) <= 0:
            return proto_identity

        # Fall back defensively if num_proto_per_class is unset/malformed.
        nppc = getattr(self, 'num_proto_per_class', None)
        try:
            nppc = int(nppc)
        except Exception:
            nppc = 0
        if nppc <= 0:
            nppc = max(1, int(num_prototypes) // max(1, int(output_classes)))

        for j in range(int(num_prototypes)):
            cls = j // nppc
            cls = min(int(output_classes) - 1, int(cls))
            proto_identity[j, cls] = 1
        return proto_identity

    def _finite(self, value, name):
        return audit_finite(value, name, self)

    def forward(
        self,
        batch_data,
        text_data,
        labels=None,
        return_alignment_loss=False,
        return_contrastive_loss=False,
        return_multilayer_logits=False,
        return_features=False,
        cache_interpret=False,
        descriptor_features=None,
    ):
        """
        Main forward pass with multi-step symmetrical cross-attn,
        local top-k prototype selection if desired,
        multi-modal merging logic called externally, etc.
        """
        ablation_mode = getattr(self, "ablation_mode", "full")
        self._audit_batch = batch_data
        text_inputs = None
        if self.token_cache is not None:
            text_inputs = self.token_cache.project(batch_data.graph_id, text_data, self.text_input_proj)
        if ablation_mode != "text_only":
            self._finite(batch_data.x, "graph input")
        if ablation_mode != "graph_only" and torch.is_tensor(text_data):
            self._finite(text_data, "text input")

        # 1) Encode text (strict graph_only disables real text features)
        if ablation_mode == "graph_only":
            if text_data is not None and hasattr(text_data, "size") and text_data.dim() > 0:
                _bs = int(text_data.size(0))
            else:
                _bs = int(batch_data.batch.max().item()) + 1
            text_emb_list = [torch.zeros((_bs, self.text_hidden_dim), device=self.device) for _ in range(len(self.gnn_layers))]
        else:
            text_emb_list = self._encode_text_multi_layers(text_data)

        local_use_cross_attention = bool(self.use_cross_attention) and (ablation_mode == "full") and (not self.concat_fusion_ablation)
        local_use_alignment_unified = bool(self.use_alignment_unified_prototypes) and (ablation_mode == "full")
        local_use_unified = bool(self.use_unified_prototypes) and (ablation_mode == "full")
        local_enable_modal_proto_alignment = bool(self.enable_modal_proto_alignment) and (ablation_mode == "full")
        local_enable_inter_class_contrastive = bool(self.enable_inter_class_contrastive) and (ablation_mode == "full")

        # 2) GNN pass
        node_features = batch_data.x
        edge_index, batch_idx = batch_data.edge_index, batch_data.batch

        # ---- Safety fix: make sure edge_index is 2D [2, E] and on the right device ----
        # Some processed graphs may contain empty/flattened edge_index which crashes PyG (Expected 2D).
        if edge_index is None:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=node_features.device)
        else:
            # Convert list/tuple to tensor
            if isinstance(edge_index, (list, tuple)):
                edge_index = torch.as_tensor(edge_index, dtype=torch.long)
            # Fix shape
            if edge_index.dim() == 1:
                if edge_index.numel() == 0:
                    edge_index = edge_index.view(2, 0)
                elif edge_index.numel() % 2 == 0:
                    edge_index = edge_index.view(2, -1)
                else:
                    # Fallback: treat as edgeless graph
                    edge_index = torch.empty((2, 0), dtype=torch.long)
            elif edge_index.dim() == 2:
                # Sometimes saved as [E, 2]
                if edge_index.size(0) != 2 and edge_index.size(1) == 2:
                    edge_index = edge_index.t().contiguous()
            else:
                # Unexpected rank
                edge_index = torch.empty((2, 0), dtype=torch.long)

            edge_index = edge_index.to(node_features.device).long()
        batch_idx = batch_idx.to(node_features.device)

        # Keep self.device in sync with the actual tensor/device (avoid CPU/CUDA mismatch after model.to()).
        self.device = node_features.device


        layer_graph_emb_list = []
        layer_graph_base_emb_list = []
        layer_text_emb_list = []

        alignment_loss_total = torch.tensor(0.0, device=self.device)
        contrast_loss_total = torch.tensor(0.0, device=self.device)
        cross_layer_loss_total = torch.tensor(0.0, device=self.device)

        all_layer_logits = []
        readout_keys = {}
        prev_graph_emb = None

        # For paper-style prototype interpretation (Appendix A.3): cache intermediate tensors when requested
        layer_node_features_list = [] if cache_interpret else None

        # ---- Graph encoder pass ----
        if ablation_mode == "text_only":
            for i, dim in enumerate(self.gnn_hidden_dims):
                text_i = text_emb_list[self.layer_mapping[i]]
                graph_i = text_i.new_zeros((text_i.size(0), dim))
                layer_graph_emb_list.append(graph_i)
                layer_graph_base_emb_list.append(graph_i)
                layer_text_emb_list.append(text_i)
        elif str(self.gnn_type).lower().startswith("molmcl") and (self.molmcl_encoder is not None):
            # Encode once with MolMCL (backbone + prompt aggregation)
            # Returns:
            #   graph_rep: (B, molmcl_emb_dim) composite representation
            #   layer_graph_reps: list[(B, molmcl_emb_dim)] per backbone layer (mean pooled)
            # Optionally:
            #   layer_node_reps: list[(num_nodes, molmcl_emb_dim)] for interpretability
            request_node_reps = (bool(self.atom_scale) or text_inputs is not None
                                 or bool(cache_interpret) or self.cross_attention_granularity == "token")
            try:
                mol_out = self.molmcl_encoder.encode(
                    batch_data,
                    return_layer_reps=True,
                    return_node_reps=request_node_reps,
                    return_scores=False,
                )
            except TypeError:
                mol_out = self.molmcl_encoder.encode(batch_data)

            graph_rep_comp = mol_out.get("graph_rep", None)
            layer_graph_reps_src = mol_out.get("layer_graph_reps", None)
            layer_node_reps_src = mol_out.get("layer_node_reps", None) if request_node_reps else None

            if graph_rep_comp is None:
                raise RuntimeError("MolMCL encoder returned graph_rep=None. Please check your MolMCLGraphEncoder implementation.")

            # Fallback: if per-layer reps are unavailable, replicate the composite rep.
            if layer_graph_reps_src is None:
                layer_graph_reps_src = [graph_rep_comp for _ in range(max(1, int(getattr(self.molmcl_encoder, "num_layer", 1))))]

            for i in range(len(self.gnn_layers)):
                # select a backbone layer index (0..src_L-1)
                src_idx = -1
                if self.molmcl_layer_map is not None and i < len(self.molmcl_layer_map):
                    src_idx = int(self.molmcl_layer_map[i])

                # Use MolMCL composite rep on the last layer; otherwise use mean-pooled layer reps.
                if i == len(self.gnn_layers) - 1:
                    rep_i = graph_rep_comp
                else:
                    if 0 <= src_idx < len(layer_graph_reps_src):
                        rep_i = layer_graph_reps_src[src_idx]
                    else:
                        rep_i = layer_graph_reps_src[-1]

                # Project to this model's expected per-layer dim
                graph_emb_i = self.molmcl_layer_projs[i](rep_i) if self.molmcl_layer_projs is not None else rep_i

                graph_tokens_i = None
                graph_token_mask_i = None
                nf = None
                if layer_node_reps_src is not None:
                    try:
                        if 0 <= src_idx < len(layer_node_reps_src):
                            nf = layer_node_reps_src[src_idx]
                        else:
                            nf = layer_node_reps_src[-1]
                    except Exception:
                        nf = None
                if nf is not None and (text_inputs is not None or self.cross_attention_granularity == "token"):
                    node_tokens = self.molmcl_layer_projs[i](nf) if self.molmcl_layer_projs is not None else nf
                    graph_tokens_i, graph_token_mask_i = to_dense_batch(node_tokens, batch_idx)

                # cache node features for interpretability (optional)
                if cache_interpret and nf is not None:
                    try:
                        nf.retain_grad()
                    except Exception:
                        pass
                    layer_node_features_list.append(nf)

                # gating (same as original)
                if self.enable_gating and i > 0:
                    alpha_i = torch.sigmoid(self.gate_params[i - 1])
                    if prev_graph_emb is not None and prev_graph_emb.size() == graph_emb_i.size():
                        graph_emb_i = alpha_i * graph_emb_i + (1.0 - alpha_i) * prev_graph_emb

                # text embedding for this layer (mapping logic)
                text_layer_idx = self.layer_mapping[i]
                current_text_emb = text_emb_list[text_layer_idx]
                graph_base_emb_i = graph_emb_i

                if local_use_cross_attention and self.multi_step_cross_attn and self._should_interact_at_layer(i):
                    graph_emb_i, current_text_emb = self._apply_cross_modal_attention(
                        i,
                        graph_emb_i,
                        current_text_emb,
                        text_layer_idx,
                        graph_tokens=graph_tokens_i,
                        graph_token_mask=graph_token_mask_i,
                        readout_keys=readout_keys,
                        text_inputs=text_inputs,
                    )
                elif not self._should_interact_at_layer(i):
                    pass

                prev_graph_emb = graph_emb_i
                layer_graph_base_emb_list.append(graph_base_emb_i)
                layer_graph_emb_list.append(graph_emb_i)
                layer_text_emb_list.append(current_text_emb)
        else:
            # Vanilla GNN branch (GIN/GCN/GAT/...)
            # Ensure node features are float for PyG convs (some featurizers store them as int/long)
            if hasattr(node_features, "is_floating_point") and (not node_features.is_floating_point()):
                node_features = node_features.float()
            for i, gin_layer in enumerate(self.gnn_layers):
                node_features = gin_layer(node_features, edge_index)
                node_features = F.relu(node_features)

                if cache_interpret:
                    # Retain gradients for node-level attribution to a selected prototype
                    try:
                        node_features.retain_grad()
                    except Exception:
                        pass
                    layer_node_features_list.append(node_features)
                graph_emb_i = global_mean_pool(node_features, batch_idx)
                graph_tokens_i = None
                graph_token_mask_i = None
                if self.cross_attention_granularity == "token":
                    graph_tokens_i, graph_token_mask_i = to_dense_batch(node_features, batch_idx)

                # gating
                if self.enable_gating and i > 0:
                    alpha_i = torch.sigmoid(self.gate_params[i - 1])
                    if prev_graph_emb is not None and prev_graph_emb.size() == graph_emb_i.size():
                        graph_emb_i = alpha_i * graph_emb_i + (1.0 - alpha_i) * prev_graph_emb

                # Use new layer mapping logic
                text_layer_idx = self.layer_mapping[i]
                current_text_emb = text_emb_list[text_layer_idx]
                graph_base_emb_i = graph_emb_i

                if local_use_cross_attention and self.multi_step_cross_attn and self._should_interact_at_layer(i):
                    graph_emb_i, current_text_emb = self._apply_cross_modal_attention(
                        i,
                        graph_emb_i,
                        current_text_emb,
                        text_layer_idx,
                        graph_tokens=graph_tokens_i,
                        graph_token_mask=graph_token_mask_i,
                    )
                elif not self._should_interact_at_layer(i):
                    # Layers that do not interact, keep original embeddings
                    pass

                prev_graph_emb = graph_emb_i
                layer_graph_base_emb_list.append(graph_base_emb_i)
                layer_graph_emb_list.append(graph_emb_i)
                layer_text_emb_list.append(current_text_emb)
        # 3) Prototypes + alignment + classification
        final_logits = None
        layer_fusion_emb_list = []  # Store fused features
        layer_aligned_proto_distances_list = []  # Store aligned prototype distances
        
        prototype_alignment_loss = torch.tensor(0.0, device=self.device)

        for i, (graph_emb_i, text_emb_i, graph_base_emb_i) in enumerate(
            zip(layer_graph_emb_list, layer_text_emb_list, layer_graph_base_emb_list)
        ):
            if self.local_use_alignment_unified:
                if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                    unified_proto = self.aligned_unified_proto_vectors_list[i]
                    aligned_graph_emb = self.graph_to_alignment[i](graph_emb_i)
                    aligned_text_emb = self.text_to_alignment[i](text_emb_i)
                else:
                    if i == len(self.gnn_layers) - 1:
                        unified_proto = self.aligned_unified_proto_vectors
                        aligned_graph_emb = self.graph_to_alignment(graph_emb_i)
                        aligned_text_emb = self.text_to_alignment(text_emb_i)
                    else:
                        unified_proto = None
                        aligned_graph_emb = None
                        aligned_text_emb = None
                
                if unified_proto is not None and aligned_graph_emb is not None and aligned_text_emb is not None:
                    graph_text_alignment_loss = F.mse_loss(aligned_graph_emb, aligned_text_emb)
                    prototype_alignment_loss += self.proto_alignment_alpha * graph_text_alignment_loss
                    
                    aligned_fusion_emb = 0.5 * aligned_graph_emb + 0.5 * aligned_text_emb
                    
                    unified_sim, unified_dist = self._compute_prototype_distances(aligned_fusion_emb, unified_proto)
                    layer_aligned_proto_distances_list.append(unified_sim)
                else:
                    layer_aligned_proto_distances_list.append(None)
                    
            elif local_use_unified:
                if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                    fused_graph = self.graph_to_fusion[i](graph_emb_i)
                    fused_text = self.text_to_fusion[i](text_emb_i)
                    if self.concat_fusion_ablation:
                        fusion_emb_i = self.concat_to_fusion[i](torch.cat([graph_emb_i, text_emb_i], dim=-1))
                    else:
                        fusion_emb_i = fused_graph + fused_text  # Simple addition fusion
                    up_vec = self.unified_proto_vectors_list[i]
                else:
                    if i == len(self.gnn_layers) - 1:
                        fused_graph = self.graph_to_fusion[0](graph_emb_i)
                        fused_text = self.text_to_fusion[0](text_emb_i)
                        if self.concat_fusion_ablation:
                            fusion_emb_i = self.concat_to_fusion[0](torch.cat([graph_emb_i, text_emb_i], dim=-1))
                        else:
                            fusion_emb_i = fused_graph + fused_text
                        up_vec = self.unified_proto_vectors
                    else:
                        fusion_emb_i = None
                        up_vec = None
                
                layer_fusion_emb_list.append(fusion_emb_i)
                layer_aligned_proto_distances_list.append(None)  # Unified prototypes mode does not use alignment
                
                sim_i = None
                if up_vec is not None and fusion_emb_i is not None:
                    sim_i, min_dist_i = self._compute_prototype_distances(fusion_emb_i, up_vec)
                    # local top-k
                    if self.enable_local_topk_inference and sim_i is not None:
                        sim_i = self._top_k_sparsify(sim_i, k=self.local_topk_k)
                        
                
            else:
                # Graph proto
                if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                    gp_vec = self.graph_proto_vectors_list[i] if self.graph_proto_vectors_list is not None else None
                else:
                    # single-level => only final layer
                    if i == len(self.gnn_layers) - 1 and self.graph_proto_vectors is not None:
                        gp_vec = self.graph_proto_vectors
                    else:
                        gp_vec = None

                sim_i = None
                if gp_vec is not None:
                    sim_i, min_dist_i = self._compute_prototype_distances(graph_emb_i, gp_vec)
                    # local top-k
                    if self.enable_local_topk_inference and sim_i is not None:
                        sim_i = self._top_k_sparsify(sim_i, k=self.local_topk_k)

                # text proto
                if self.local_enable_modal_proto_alignment:
                    if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                        if self.text_proto_vectors_list is not None and i < len(self.text_proto_vectors_list):
                            tp_vec = self.text_proto_vectors_list[i]
                        else:
                            tp_vec = None
                    else:
                        # single-level
                        if i == len(self.gnn_layers) - 1 and self.text_proto_vectors is not None:
                            tp_vec = self.text_proto_vectors
                        else:
                            tp_vec = None

                    if tp_vec is not None:
                        tsim_i, tmin_dist_i = self._compute_prototype_distances(text_emb_i, tp_vec)
                        if self.enable_local_topk_inference and tsim_i is not None:
                            tsim_i = self._top_k_sparsify(tsim_i, k=self.local_topk_k)
                        # alignment
                        align_loss_i = self._compute_alignment_loss(sim_i, tsim_i)
                        alignment_loss_total += align_loss_i
                
                layer_aligned_proto_distances_list.append(None)  # Separated prototypes mode does not use alignment unified prototypes

            # classification / regression head input depends on ablation mode
            if ablation_mode == "text_only":
                head_input = text_emb_i
            elif self.concat_fusion_ablation and ablation_mode == "full":
                head_input = self.concat_to_hidden[i](torch.cat([graph_emb_i, text_emb_i], dim=-1))
            else:
                detach_cross_for_pred = (
                    self.detach_cross_modal_for_prediction
                    and self.task_type == "regression"
                    and ablation_mode == "full"
                )
                if detach_cross_for_pred:
                    head_input = graph_base_emb_i + (graph_emb_i - graph_base_emb_i).detach()
                else:
                    head_input = graph_emb_i
                if (
                    self.enable_prediction_feature_gate
                    and self.task_type == "regression"
                    and ablation_mode == "full"
                    and not self.concat_fusion_ablation
                ):
                    graph_base_input = self._finite(graph_base_emb_i, "graph_base_emb_i")
                    if detach_cross_for_pred:
                        graph_cross_for_pred = graph_base_emb_i + (graph_emb_i - graph_base_emb_i).detach()
                    else:
                        graph_cross_for_pred = graph_emb_i
                    graph_cross_input = self._finite(graph_cross_for_pred, "graph_cross_for_pred")
                    text_gate_input = self._finite(text_emb_i, "text_emb_i")
                    pred_gate_i = self.prediction_feature_gate_layers[i](
                        torch.cat([graph_base_input, graph_cross_input, text_gate_input], dim=-1)
                    )
                    head_input = pred_gate_i * graph_cross_input + (1.0 - pred_gate_i) * graph_base_input

            if self.enable_multilayer_supervision:
                head_input = self._finite(head_input, "head_input")
                if self.atom_scale:
                    if i not in readout_keys or layer_node_reps_src is None:
                        raise RuntimeError("Missing atom states or text key for this interaction layer")
                    nodes = self.molmcl_layer_projs[i](layer_node_reps_src[self.molmcl_layer_map[i]])
                    logits_i = atom_readout(self.layer_classifiers[i], head_input, readout_keys[i],
                                            nodes, batch_idx, self.atom_scale)
                else:
                    logits_i = self.layer_classifiers[i](head_input)
                if (
                    self.enable_graph_anchored_text_correction
                    and self.task_type == "regression"
                    and ablation_mode == "full"
                    and not self.concat_fusion_ablation
                ):
                    graph_base_input = self._finite(graph_base_emb_i, "graph_base_emb_i")
                    text_corr_input = self._finite(text_emb_i, "text_emb_i")
                    text_corr_input = self.text_correction_text_projs[i](text_corr_input)
                    text_corr_input = self._finite(text_corr_input, "text_corr_input")
                    graph_logits_i = self.graph_branch_classifiers[i](graph_base_input)
                    corr_features_i = torch.cat(
                        [graph_base_input, text_corr_input, graph_base_input * text_corr_input], dim=-1
                    )
                    logits_i = graph_logits_i + self.text_correction_heads[i](corr_features_i)
                elif (
                    self.enable_prediction_mixture_head
                    and self.task_type == "regression"
                    and ablation_mode == "full"
                    and not self.concat_fusion_ablation
                ):
                    graph_base_input = self._finite(graph_base_emb_i, "graph_base_emb_i")
                    text_gate_input = self._finite(text_emb_i, "text_emb_i")
                    graph_logits_i = self.graph_branch_classifiers[i](graph_base_input)
                    mix_gate_i = self.mixture_gate_layers[i](torch.cat([graph_base_input, text_gate_input], dim=-1))
                    logits_i = mix_gate_i * logits_i + (1.0 - mix_gate_i) * graph_logits_i
                all_layer_logits.append(logits_i)
            else:
                if i == len(self.gnn_layers) - 1:
                    head_input = self._finite(head_input, "head_input")
                    logits_i = self.layer_classifiers[-1](head_input)
                    if (
                        self.enable_graph_anchored_text_correction
                        and self.task_type == "regression"
                        and ablation_mode == "full"
                        and not self.concat_fusion_ablation
                    ):
                        graph_base_input = self._finite(graph_base_emb_i, "graph_base_emb_i")
                        text_corr_input = self._finite(text_emb_i, "text_emb_i")
                        text_corr_input = self.text_correction_text_projs[-1](text_corr_input)
                        text_corr_input = self._finite(text_corr_input, "text_corr_input")
                        graph_logits_i = self.graph_branch_classifiers[-1](graph_base_input)
                        corr_features_i = torch.cat(
                            [graph_base_input, text_corr_input, graph_base_input * text_corr_input], dim=-1
                        )
                        logits_i = graph_logits_i + self.text_correction_heads[-1](corr_features_i)
                    elif (
                        self.enable_prediction_mixture_head
                        and self.task_type == "regression"
                        and ablation_mode == "full"
                        and not self.concat_fusion_ablation
                    ):
                        graph_base_input = self._finite(graph_base_emb_i, "graph_base_emb_i")
                        text_gate_input = self._finite(text_emb_i, "text_emb_i")
                        graph_logits_i = self.graph_branch_classifiers[-1](graph_base_input)
                        mix_gate_i = self.mixture_gate_layers[-1](torch.cat([graph_base_input, text_gate_input], dim=-1))
                        logits_i = mix_gate_i * logits_i + (1.0 - mix_gate_i) * graph_logits_i
                    all_layer_logits.append(logits_i)

        # cross-layer consistency
        if self.enable_cross_layer_consistency:
            for i in range(len(layer_graph_emb_list) - 1):
                a = layer_graph_emb_list[i]
                b = layer_graph_emb_list[i + 1]
                target_dev = next(self.parameters()).device
                if hasattr(a, 'device') and a.device != target_dev:
                    a = a.to(target_dev)
                if hasattr(b, 'device') and b.device != target_dev:
                    b = b.to(target_dev)
                cross_layer_loss_total += self.consistency_mse(a, b)
            cross_layer_loss_total *= self.cross_layer_alpha

        # Shared trainable softmax aggregation; single-layer mode has no aggregation.
        if self.enable_multilayer_supervision:
            final_logits = aggregate_layer_logits(all_layer_logits, self.layer_aggregation_logits)
        else:
            final_logits = all_layer_logits[-1]

        self._finite(final_logits, "final_logits")

        if ablation_mode == 'full' and self.descriptor_fusion_encoder is not None:
            if descriptor_features is None or descriptor_features.shape != (final_logits.size(0), self.descriptor_fusion_dim):
                audit_fail(self, 'Enabled descriptor fusion requires matching descriptor features')

        if (
            ablation_mode == "full"
            and self.descriptor_fusion_encoder is not None
            and descriptor_features is not None
            and self.task_type == "regression"
        ):
            desc_input = descriptor_features.to(final_logits.device).float()
            if desc_input.dim() == 1:
                desc_input = desc_input.unsqueeze(0)
            if desc_input.size(0) == final_logits.size(0) and desc_input.size(1) == self.descriptor_fusion_dim:
                desc_input = self._finite(desc_input, "desc_input")
                desc_emb = self.descriptor_fusion_encoder(desc_input)
                desc_emb = self._finite(desc_emb, "desc_emb")
                graph_context = layer_graph_emb_list[-1]
                graph_context = self._finite(graph_context, "graph_context")
                fusion_context = torch.cat([graph_context, desc_emb], dim=-1)
                if self.descriptor_fusion_mode in {
                    "contextual_correction",
                    "context_correction",
                    "conditional_correction",
                }:
                    desc_logits = self.descriptor_fusion_context_head(fusion_context)
                else:
                    desc_logits = self.descriptor_fusion_head(desc_emb)
                if self.descriptor_fusion_max_correction > 0.0:
                    max_corr = float(self.descriptor_fusion_max_correction)
                    desc_logits = max_corr * torch.tanh(desc_logits / max_corr)
                desc_gate = self.descriptor_fusion_gate(fusion_context)
                if self.descriptor_fusion_mode in {"gate", "gated", "mixture"}:
                    scaled_gate = torch.clamp(float(self.descriptor_fusion_scale) * desc_gate, 0.0, 1.0)
                    final_logits = (1.0 - scaled_gate) * final_logits + scaled_gate * desc_logits
                else:
                    final_logits = final_logits + float(self.descriptor_fusion_scale) * desc_gate * desc_logits
                final_logits = self._finite(final_logits, "final_logits")

        descriptor_aux_pred = None
        if self.descriptor_aux_head is not None and layer_graph_emb_list:
            if self.descriptor_aux_source in {"mean", "avg", "average"}:
                descriptor_features = torch.stack(layer_graph_emb_list, dim=0).mean(dim=0)
            elif self.descriptor_aux_source in {"learnable", "layeragg", "aggregation"} and self.enable_learnable_layer_aggregation:
                desc_weights = torch.softmax(self.layer_aggregation_logits[:len(layer_graph_emb_list)], dim=0)
                descriptor_features = 0
                for w, feat_i in zip(desc_weights, layer_graph_emb_list):
                    descriptor_features = descriptor_features + w * feat_i
            else:
                descriptor_features = layer_graph_emb_list[-1]
            descriptor_features = self._finite(descriptor_features, "descriptor_features")
            descriptor_aux_pred = self.descriptor_aux_head(descriptor_features)
            descriptor_aux_pred = self._finite(descriptor_aux_pred, "descriptor_aux_pred")

        # 4) Basic contrastive
        inter_class_contrastive_loss = torch.tensor(0.0, device=self.device)
        
        # Only keep inter-class prototype contrastive learning (prototype vs prototype)
        if local_enable_inter_class_contrastive:
            if self.local_use_alignment_unified:
                # Alignment unified prototypes inter-class contrastive learning
                if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                    final_unified_proto = self.aligned_unified_proto_vectors_list[-1]
                    final_class_identity = self.aligned_unified_proto_class_identity_list[-1]
                else:
                    final_unified_proto = self.aligned_unified_proto_vectors
                    final_class_identity = self.aligned_unified_proto_class_identity
                    
                if final_unified_proto is not None and final_class_identity is not None:
                    inter_class_contrastive_loss = self._inter_class_prototype_contrastive(
                        final_unified_proto, final_class_identity
                    )
            elif local_use_unified:
                # Unified prototypes inter-class contrastive learning  
                if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                    final_up = self.unified_proto_vectors_list[-1]
                    if hasattr(self, 'unified_proto_class_identity_list'):
                        final_class_identity = self.unified_proto_class_identity_list[-1]
                    else:
                        final_class_identity = None
                else:
                    final_up = self.unified_proto_vectors
                    if hasattr(self, 'unified_proto_class_identity'):
                        final_class_identity = self.unified_proto_class_identity
                    else:
                        final_class_identity = None
                    
                if final_up is not None and final_class_identity is not None:
                    inter_class_contrastive_loss = self._inter_class_prototype_contrastive(
                        final_up, final_class_identity
                    )

        finegrained_loss = torch.tensor(0.0, device=self.device)


        # -----------------------------
        # Paper objectives (Eq.20/25/26/29)
        # -----------------------------
        paper_align_loss = torch.tensor(0.0, device=self.device)
        paper_proto_loss = torch.tensor(0.0, device=self.device)

        need_paper_align = bool(return_alignment_loss)
        need_paper_proto = bool(return_contrastive_loss)
        if getattr(self, 'enable_paper_objectives', False) and (need_paper_align or need_paper_proto):
            try:
                # Use unified prototypes (paper setting)
                if getattr(self, 'use_unified_prototypes', False):
                    if getattr(self, 'use_multi_level_proto', False) and getattr(self, 'separate_protos_for_each_layer', False):
                        proto_vec = self.unified_proto_vectors_list[-1]
                        proto_cid = self.unified_proto_class_identity_list[-1]
                    else:
                        proto_vec = getattr(self, 'unified_proto_vectors', None)
                        proto_cid = getattr(self, 'unified_proto_class_identity', None)

                    if proto_vec is not None and proto_cid is not None and len(layer_graph_emb_list) > 0 and len(layer_text_emb_list) > 0:
                        # Eq.(13): layer aggregation (mean)
                        zbar_g = torch.stack(layer_graph_emb_list, dim=0).mean(dim=0)
                        zbar_t = torch.stack(layer_text_emb_list, dim=0).mean(dim=0)

                        # Eq.(14): project into prototype space (Dp)
                        proj_g = self.graph_to_fusion[-1]
                        proj_t = self.text_to_fusion[-1]
                        z_p_g = proj_g(zbar_g)
                        z_p_t = proj_t(zbar_t)

                        if need_paper_align:
                            # Eq.(15)-(20): alpha distributions and KL(alpha_g || alpha_t)
                            K = int(getattr(self, 'proto_top_k', 5))
                            alpha_g = self._paper_build_alpha(z_p_g, proto_vec, k=K)
                            alpha_t = self._paper_build_alpha(z_p_t, proto_vec, k=K)
                            paper_align_loss = self._paper_align_kl(alpha_g, alpha_t)

                        if need_paper_proto:
                            # Eq.(25)(26): prototype contrastive loss
                            paper_proto_loss = self._paper_proto_contrastive(proto_vec, proto_cid)
                else:
                    raise RuntimeError("Paper auxiliary objectives require unified prototypes")
                for name, needed, loss in (("align", need_paper_align, paper_align_loss), ("proto", need_paper_proto, paper_proto_loss)):
                    if needed:
                        self._finite(loss, name)
                        if self.training and torch.is_grad_enabled() and not loss.requires_grad:
                            raise RuntimeError(f"Requested {name} objective has no gradient path")
            except Exception as exc:
                audit_fail(self, f"Paper auxiliary objective failed: {exc}")

        if ablation_mode in {"graph_only", "text_only"}:
            alignment_loss_total = torch.tensor(0.0, device=self.device)
            prototype_alignment_loss = torch.tensor(0.0, device=self.device)
            inter_class_contrastive_loss = torch.tensor(0.0, device=self.device)
            contrast_loss_total = torch.tensor(0.0, device=self.device)
            cross_layer_loss_total = torch.tensor(0.0, device=self.device)

        total_aux_loss = (
            alignment_loss_total + prototype_alignment_loss + 
            inter_class_contrastive_loss + cross_layer_loss_total
        )

        # Return
        if cache_interpret:
            # Store tensors for post-hoc prototype activation visualization / substructure explanation
            self._interpret_cache = {
                "layer_node_features_list": layer_node_features_list,
                "layer_graph_emb_list": layer_graph_emb_list,
                "layer_text_emb_list": layer_text_emb_list,
                "batch_idx": batch_idx,
            }

        if not self.training and self.structural_prototype is not None:
            final_logits = self.structural_prototype.correct(final_logits, batch_data.graph_id)

        if return_features:
            # Return features for t-SNE visualization
            # Default outputs keep backward compatibility (last-layer features).
            # Additional *_avg outputs are paper-aligned aggregated features
            # computed by averaging over all interaction layers.
            agg_graph_features = None
            agg_text_features = None
            agg_fusion_features = None

            if layer_graph_emb_list:
                agg_graph_features = torch.stack(layer_graph_emb_list, dim=0).mean(dim=0)

            if layer_text_emb_list:
                agg_text_features = torch.stack(layer_text_emb_list, dim=0).mean(dim=0)

            if layer_fusion_emb_list:
                agg_fusion_features = torch.stack(layer_fusion_emb_list, dim=0).mean(dim=0)

            features_dict = {
                'graph_features': layer_graph_emb_list[-1] if layer_graph_emb_list else None,
                'text_features': layer_text_emb_list[-1] if layer_text_emb_list else None,
                'fusion_features': layer_fusion_emb_list[-1] if layer_fusion_emb_list else None,
                'graph_features_avg': agg_graph_features,
                'text_features_avg': agg_text_features,
                'fusion_features_avg': agg_fusion_features,
            }

            if ablation_mode == "graph_only":
                features_dict['fusion_features'] = features_dict['graph_features']
                features_dict['fusion_features_avg'] = features_dict['graph_features_avg']
            elif ablation_mode == "text_only":
                features_dict['fusion_features'] = features_dict['text_features']
                features_dict['fusion_features_avg'] = features_dict['text_features_avg']
            elif self.concat_fusion_ablation and features_dict['graph_features'] is not None and features_dict['text_features'] is not None:
                features_dict['fusion_features'] = self.concat_to_hidden[-1](torch.cat([features_dict['graph_features'], features_dict['text_features']], dim=1))
                if features_dict['graph_features_avg'] is not None and features_dict['text_features_avg'] is not None:
                    features_dict['fusion_features_avg'] = self.concat_to_hidden[-1](torch.cat([features_dict['graph_features_avg'], features_dict['text_features_avg']], dim=1))

            # Compatibility with old fusion logic
            if features_dict['fusion_features'] is None:
                if features_dict['text_features'] is not None and features_dict['graph_features'] is not None:
                    features_dict['fusion_features'] = torch.cat(
                        [features_dict['graph_features'], features_dict['text_features']], dim=1
                    )
                else:
                    features_dict['fusion_features'] = features_dict['graph_features']

            if features_dict['fusion_features_avg'] is None:
                if features_dict['text_features_avg'] is not None and features_dict['graph_features_avg'] is not None:
                    features_dict['fusion_features_avg'] = torch.cat(
                        [features_dict['graph_features_avg'], features_dict['text_features_avg']], dim=1
                    )
                else:
                    features_dict['fusion_features_avg'] = features_dict['graph_features_avg']

            return features_dict
            
        elif return_alignment_loss and return_contrastive_loss:
            # Preferred: return a loss dict so trainer can apply paper weights (Eq.29)
            return final_logits, layer_graph_emb_list[-1], {
                "align": paper_align_loss,
                "proto": paper_proto_loss,
                "other": total_aux_loss,
                "descriptor_aux_pred": descriptor_aux_pred,
            }
        elif return_alignment_loss:
            return (
                final_logits,
                layer_graph_emb_list[-1],
                paper_align_loss,
            )
        elif return_contrastive_loss:
            return (
                final_logits,
                layer_graph_emb_list[-1],
                paper_proto_loss,
            )
        else:
            if return_multilayer_logits:
                return final_logits, layer_graph_emb_list, all_layer_logits
            else:
                return final_logits, layer_graph_emb_list[-1]

    def _masked_mean(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return x.mean(dim=1)
        mask = mask.to(device=x.device, dtype=torch.bool)
        if mask.dim() != 2 or mask.size(0) != x.size(0) or mask.size(1) != x.size(1):
            return x.mean(dim=1)
        weights = mask.to(dtype=x.dtype).unsqueeze(-1)
        denom = weights.sum(dim=1).clamp(min=1.0)
        return (x * weights).sum(dim=1) / denom

    def _encode_text_multi_layers(self, text_data):
        # Supports both legacy pooled embeddings [B, D] and token embeddings [B, T, D].
        if text_data.dim() == 2:
            text_mask = torch.ones((text_data.size(0), 1), dtype=torch.bool, device=text_data.device)
            text_data = self.text_input_proj(text_data)
            x = self.text_fc_in(text_data).unsqueeze(1)
        elif text_data.dim() == 3:
            text_mask = text_data.detach().abs().sum(dim=-1) > 0
            empty_rows = ~text_mask.any(dim=1)
            if empty_rows.any():
                text_mask[empty_rows, 0] = True
            text_data = self.text_input_proj(text_data)
            x = self.text_fc_in(text_data)
        else:
            raise ValueError(f"text_data must be [B,D] or [B,T,D], got shape={tuple(text_data.shape)}")

        outputs = []
        token_outputs = []
        for enc in self.text_encoders:
            x = enc(x)
            token_outputs.append(x)
            outputs.append(self._masked_mean(x, text_mask))
        self._last_text_token_list = token_outputs
        self._last_text_token_mask = text_mask
        return outputs

    def _token_cross_attention_available(self, graph_tokens, graph_token_mask, text_layer_idx: int) -> bool:
        token_list = getattr(self, "_last_text_token_list", None)
        if not token_list or text_layer_idx >= len(token_list):
            return False
        if graph_tokens is None or graph_token_mask is None:
            return False
        text_tokens = token_list[text_layer_idx]
        return bool(text_tokens.dim() == 3 and graph_tokens.dim() == 3 and text_tokens.size(1) > 1 and graph_tokens.size(1) > 1)

    def _apply_cross_modal_attention(
        self,
        layer_idx: int,
        graph_emb_i: torch.Tensor,
        current_text_emb: torch.Tensor,
        text_layer_idx: int,
        graph_tokens: torch.Tensor | None = None,
        graph_token_mask: torch.Tensor | None = None,
        readout_keys=None,
        text_inputs=None,
    ):
        if text_inputs is not None:
            return token_attention(self, layer_idx, graph_emb_i, current_text_emb,
                                   graph_tokens, graph_token_mask, text_inputs)

        use_token_attention = (
            self.cross_attention_granularity == "token"
            and self._token_cross_attention_available(graph_tokens, graph_token_mask, text_layer_idx)
        )

        if self.cross_attention_granularity == "token" and not use_token_attention:
            if self.strict_token_cross_attention:
                raise RuntimeError(
                    "Token-level cross-attention was requested, but graph node tokens or text token embeddings "
                    "were unavailable. Provide [B,T,D] text embeddings and node-level graph reps."
                )

        graph_to_text_scale = float(getattr(self, "graph_to_text_update_scale", getattr(self, "cross_modal_update_scale", 1.0)))
        text_to_graph_scale = float(getattr(self, "text_to_graph_update_scale", getattr(self, "cross_modal_update_scale", 1.0)))

        if use_token_attention:
            text_tokens = self._last_text_token_list[text_layer_idx]
            text_mask = getattr(self, "_last_text_token_mask", None)
            if text_mask is None or text_mask.size(0) != text_tokens.size(0) or text_mask.size(1) != text_tokens.size(1):
                text_mask = torch.ones(text_tokens.shape[:2], dtype=torch.bool, device=text_tokens.device)
            graph_tokens = graph_tokens.to(device=graph_emb_i.device)
            graph_token_mask = graph_token_mask.to(device=graph_emb_i.device, dtype=torch.bool)
            text_tokens = text_tokens.to(device=graph_emb_i.device)
            text_mask = text_mask.to(device=graph_emb_i.device, dtype=torch.bool)

            for _ in range(self.multi_round_steps) if self.enable_multi_round_attn else [0]:
                g2t = self.graph_proj_for_text[layer_idx](graph_tokens)
                t2g = self.text_proj_for_graph[layer_idx](text_tokens)

                attn_output_text, _ = self.graph_to_text_attn_layers[layer_idx](
                    query=text_tokens,
                    key=g2t,
                    value=g2t,
                    key_padding_mask=~graph_token_mask,
                    need_weights=False,
                )
                if self.enable_cross_modal_residual_gate:
                    gate_t = torch.sigmoid(self.graph_to_text_gate_logits[layer_idx])
                    text_tokens = text_tokens + graph_to_text_scale * gate_t * attn_output_text
                else:
                    text_tokens = text_tokens + graph_to_text_scale * attn_output_text

                attn_output_graph, _ = self.text_to_graph_attn_layers[layer_idx](
                    query=graph_tokens,
                    key=t2g,
                    value=t2g,
                    key_padding_mask=~text_mask,
                    need_weights=False,
                )
                if self.enable_cross_modal_residual_gate:
                    gate_g = torch.sigmoid(self.text_to_graph_gate_logits[layer_idx])
                    graph_tokens = graph_tokens + text_to_graph_scale * gate_g * attn_output_graph
                else:
                    graph_tokens = graph_tokens + text_to_graph_scale * attn_output_graph

                if self.enable_cross_modal_layernorm:
                    text_tokens = self.text_cross_modal_norms[layer_idx](text_tokens)
                    graph_tokens = self.graph_cross_modal_norms[layer_idx](graph_tokens)

            return self._masked_mean(graph_tokens, graph_token_mask), self._masked_mean(text_tokens, text_mask)

        for _ in range(self.multi_round_steps) if self.enable_multi_round_attn else [0]:
            g2t = self.graph_proj_for_text[layer_idx](graph_emb_i).unsqueeze(1)
            t2g = self.text_proj_for_graph[layer_idx](current_text_emb).unsqueeze(1)

            text_query = current_text_emb.unsqueeze(1)
            attn_output_text, _ = self.graph_to_text_attn_layers[layer_idx](query=text_query, key=g2t, value=g2t)
            if self.enable_cross_modal_residual_gate:
                gate_t = torch.sigmoid(self.graph_to_text_gate_logits[layer_idx])
                updated_text_2d = text_query + graph_to_text_scale * gate_t * attn_output_text
            else:
                updated_text_2d = text_query + graph_to_text_scale * attn_output_text

            graph_query = graph_emb_i.unsqueeze(1)
            attn_output_graph, _ = self.text_to_graph_attn_layers[layer_idx](
                query=graph_query, key=t2g, value=t2g
            )
            if self.enable_cross_modal_residual_gate:
                gate_g = torch.sigmoid(self.text_to_graph_gate_logits[layer_idx])
                updated_graph_2d = graph_query + text_to_graph_scale * gate_g * attn_output_graph
            else:
                updated_graph_2d = graph_query + text_to_graph_scale * attn_output_graph

            if self.enable_cross_modal_layernorm:
                updated_text_2d = self.text_cross_modal_norms[layer_idx](updated_text_2d)
                updated_graph_2d = self.graph_cross_modal_norms[layer_idx](updated_graph_2d)

            graph_emb_i = updated_graph_2d.squeeze(1)
            current_text_emb = updated_text_2d.squeeze(1)

        if self.atom_scale and readout_keys is not None:
            readout_keys[layer_idx] = t2g  # key used in the final text-to-graph update
        return graph_emb_i, current_text_emb

    def _compute_prototype_distances(self, emb, prototype_vectors):
        # emb: [B, D], prototype_vectors: [P, D]
        xp = torch.mm(emb, prototype_vectors.t())  # [B, P]
        emb_sq = torch.sum(emb ** 2, dim=1, keepdim=True)  # [B, 1]
        p_sq = torch.sum(prototype_vectors ** 2, dim=1).view(1, -1)  # [1, P]

        # squared euclidean distance
        distance = -2.0 * xp + emb_sq + p_sq

        # numerical safety: distance should be >= 0
        distance = self._finite(distance, "distance")
        distance = torch.clamp(distance, min=0.0)

        min_distances = torch.min(distance, dim=1)[0]
        min_distances = self._finite(min_distances, "min_distances")

        # similarity used in ProtoPNet-style objectives
        similarity = torch.log((distance + 1.0) / (distance + self.epsilon))
        similarity = self._finite(similarity, "similarity")
        return similarity, min_distances


    # -----------------------------
    # Paper objectives helpers (Eq.20/25/26)
    # -----------------------------

    def _paper_topk_softmax(self, sim, k: int):
        # sim: (B, P) similarity scores
        # Paper Eq.(15)-(19): TopK + softmax.
        # 关键：不要用 -inf 去 mask，否则 softmax 会产生精确 0，后续 KL 里会出现 0*log(0) -> NaN 梯度
        if sim is None:
            return None
        sim = self._finite(sim, "sim")

        if k is None or int(k) <= 0:
            sim_ = sim - sim.max(dim=1, keepdim=True).values
            alpha = F.softmax(sim_, dim=1)
        else:
            k = int(k)
            topv, topi = torch.topk(sim, k=min(k, sim.size(1)), dim=1)
            mask = torch.zeros_like(sim, dtype=torch.bool)
            mask.scatter_(1, topi, True)

            neg_large = -1e4
            sim_masked = torch.where(mask, sim, torch.full_like(sim, float(neg_large)))
            sim_masked = sim_masked - sim_masked.max(dim=1, keepdim=True).values
            alpha = F.softmax(sim_masked, dim=1)

        eps = 1e-8
        alpha = torch.clamp(alpha, min=eps)
        alpha = alpha / alpha.sum(dim=1, keepdim=True).clamp(min=eps)
        return alpha

    def _paper_build_alpha(self, emb, prototypes, k: int):
        # emb: (B, Dp), prototypes: (P, Dp)
        if emb is None or prototypes is None:
            return None
        sim, _ = self._compute_prototype_distances(emb, prototypes)
        return self._paper_topk_softmax(sim, k=k)


    def _paper_align_kl(self, alpha_g, alpha_t):
        # KL(alpha_g || alpha_t) as in Eq.(20), stable implementation (avoid 0*log(0) -> NaN grad)
        if alpha_g is None or alpha_t is None:
            return torch.tensor(0.0, device=self.device)
        eps = 1e-8

        g = self._finite(alpha_g, "alpha_g")
        t = self._finite(alpha_t, "alpha_t")

        g = torch.clamp(g, min=eps)
        t = torch.clamp(t, min=eps)
        g = g / g.sum(dim=1, keepdim=True).clamp(min=eps)
        t = t / t.sum(dim=1, keepdim=True).clamp(min=eps)

        kl = (g * (torch.log(g) - torch.log(t))).sum(dim=1).mean()
        return self._finite(kl, "kl")
    def _paper_proto_contrastive(self, prototypes, proto_class_identity):
        """Prototype contrastive loss.

        - Classification/multitask: Eq.(25)-(26), positives are prototypes from the same class.
        - Regression: Eq.(27). The paper suggests clustering prototypes into 2 pseudo-classes via K-means
          to prevent prototype collapse; positives are within-cluster, negatives are cross-cluster.
        """
        if prototypes is None:
            return torch.tensor(0.0, device=self.device)

        proto = prototypes

        # cosine similarity (P,P)
        proto_n = F.normalize(proto, dim=1)
        sim = torch.mm(proto_n, proto_n.t())

        # remove self
        diag = torch.eye(sim.size(0), device=sim.device, dtype=torch.bool)
        sim = sim.masked_fill(diag, float('-inf'))

        tau = float(getattr(self, 'temperature', 0.07))
        exp_sim = torch.exp(sim / tau)  # diag -> 0 because exp(-inf)=0

        # Build positive mask
        if getattr(self, 'task_type', None) == 'regression':
            # K-means clustering on prototype vectors to form 2 pseudo-classes
            try:
                same_class_mask = self._kmeans_prototype_clustering(proto, n_clusters=2).to(sim.device)
            except Exception as exc:
                raise RuntimeError('Prototype K-means clustering failed') from exc
            pos_mask = same_class_mask & (~diag)
        else:
            if proto_class_identity is None:
                return torch.tensor(0.0, device=proto.device)
            cid = proto_class_identity.to(proto.device)
            if cid.dim() == 2:
                cls = cid.argmax(dim=1)
            else:
                cls = torch.arange(proto.size(0), device=proto.device)
            pos_mask = (cls.unsqueeze(0) == cls.unsqueeze(1)) & (~diag)

        pos_cnt = pos_mask.sum(dim=1)
        valid = pos_cnt > 0
        if valid.sum().item() == 0:
            return torch.tensor(0.0, device=proto.device)

        pos_sum = (exp_sim * pos_mask).sum(dim=1)
        pos_mean = pos_sum / pos_cnt.clamp(min=1)
        denom = exp_sim.sum(dim=1).clamp(min=1e-12)

        loss_vec = -torch.log((pos_mean + 1e-12) / (denom + 1e-12))
        return loss_vec[valid].mean()


    def _compute_alignment_loss(self, graph_sim, text_sim):
        # Stable symmetric KL (legacy path)
        if graph_sim is None or text_sim is None:
            return torch.tensor(0.0, device=self.device)

        if self.enable_sparsify_proto_alignment:
            graph_sim = self._top_k_sparsify(graph_sim, self.proto_top_k)
            text_sim = self._top_k_sparsify(text_sim, self.proto_top_k)

        if self.enable_OT_alignment and SCIPY_AVAILABLE:
            total_loss = 0.0
            B, P = graph_sim.size()
            g_dist = F.softmax(graph_sim, dim=1)
            t_dist = F.softmax(text_sim, dim=1)
            for b in range(B):
                g_vec = g_dist[b]
                t_vec = t_dist[b]
                cost_mat = (g_vec.unsqueeze(1) - t_vec.unsqueeze(0)).abs()
                cost_mat = torch.tensor(cost_mat, device=self.device).cpu().numpy()
                row_idx, col_idx = linear_sum_assignment(cost_mat)
                sum_cost = cost_mat[row_idx, col_idx].sum()
                total_loss += sum_cost
            total_loss /= B
            return self.proto_alignment_alpha * torch.tensor(total_loss, device=self.device)

        eps = 1e-8
        g = F.softmax(graph_sim - graph_sim.max(dim=1, keepdim=True).values, dim=1)
        t = F.softmax(text_sim - text_sim.max(dim=1, keepdim=True).values, dim=1)
        g = torch.clamp(self._finite(g, "g"), min=eps)
        t = torch.clamp(self._finite(t, "t"), min=eps)
        g = g / g.sum(dim=1, keepdim=True).clamp(min=eps)
        t = t / t.sum(dim=1, keepdim=True).clamp(min=eps)

        kl_gt = (t * (torch.log(t) - torch.log(g))).sum(dim=1).mean()
        kl_tg = (g * (torch.log(g) - torch.log(t))).sum(dim=1).mean()
        out = 0.5 * (kl_gt + kl_tg)
        out = self._finite(out, "out")
        return self.proto_alignment_alpha * out

    def _top_k_sparsify(self, sim, k=5):
        '''
        For inference only, we can mask all but the top-k prototypes
        '''
        if sim is None:
            return None
        if sim.dim() == 1:
            # If 1D, need to expand to 2D => (batch_size=1, P)
            sim = sim.unsqueeze(0)

        # Ensure k does not exceed the size of sim in dim=1
        with torch.no_grad():
            if sim.size(1) == 0:
                # No prototypes => return sim or None
                return sim

            k = min(k, sim.size(1))  # Avoid "selected index k out of range"

            topk_vals, topk_idx = torch.topk(sim, k=k, dim=1) 
        mask = torch.zeros_like(sim).bool()
        rows = torch.arange(sim.size(0)).unsqueeze(1)
        mask[rows, topk_idx] = True
        sparse_sim = torch.where(mask, sim, torch.tensor(float('-inf'), device=sim.device))
        return sparse_sim


    def _compute_contrastive_loss(self, proto_activations, labels=None):

        if proto_activations is None:
            return torch.tensor(0.0, device=self.device)
        
        # If no label information, fall back to original self-contrastive approach
        if labels is None:
            x = F.normalize(proto_activations, dim=1)
            sim = torch.mm(x, x.t())
            mask = torch.eye(sim.size(0), device=sim.device).bool()
            positives = sim[mask]
            negatives = sim[~mask].view(sim.size(0), sim.size(0)-1)
            pos_exp = torch.exp(positives/self.temperature)
            neg_exp = torch.exp(negatives/self.temperature).sum(dim=1)
            nce = -torch.log(pos_exp/(pos_exp+neg_exp+1e-8)).mean()
            return self.contrastive_alpha*nce
            
        # Inter-class contrastive learning based on true labels
        x = F.normalize(proto_activations, dim=1)  # [B, D]
        sim_matrix = torch.mm(x, x.t())  # [B, B]
        
        # Generate same-class and different-class masks
        labels = labels.to(proto_activations.device)
        same_class_mask = (labels.unsqueeze(0) == labels.unsqueeze(1))  # [B, B]
        diff_class_mask = ~same_class_mask  # [B, B]
        
        # Remove diagonal (self-comparison)
        diag_mask = torch.eye(sim_matrix.size(0), device=self.device).bool()
        same_class_mask = same_class_mask & (~diag_mask)
        diff_class_mask = diff_class_mask & (~diag_mask)
        
        # InfoNCE-style inter-class contrastive learning
        total_loss = 0.0
        valid_samples = 0
        
        for i in range(sim_matrix.size(0)):
            # Find same-class and different-class samples for the i-th sample
            pos_indices = same_class_mask[i].nonzero(as_tuple=True)[0]
            neg_indices = diff_class_mask[i].nonzero(as_tuple=True)[0]
            
            if len(pos_indices) > 0 and len(neg_indices) > 0:
                # Positive samples: most similar same-class samples
                pos_sim = sim_matrix[i, pos_indices].max()
                # Negative samples: all different-class samples
                neg_sims = sim_matrix[i, neg_indices]
                
                # InfoNCE loss
                pos_exp = torch.exp(pos_sim / self.temperature)
                neg_exp = torch.exp(neg_sims / self.temperature).sum()
                infonce_loss = -torch.log(pos_exp / (pos_exp + neg_exp + 1e-8))
                
                total_loss += infonce_loss
                valid_samples += 1
        
        if valid_samples > 0:
            total_loss = total_loss / valid_samples
            return self.contrastive_alpha * total_loss
        else:
            return torch.tensor(0.0, device=self.device)

    def _finegrained_contrast_protos(self, proto_matrix, use_unified=False):
        """
        Example approach: we want prototypes that share the same class
        to be close, and prototypes of different classes to be far.
        proto_matrix: [P, D]
        We'll do a simple approach: measure pairwise distances, push same
        class prototypes < threshold, or we do an InfoNCE style approach
        for each prototype as an anchor, the positives are prototypes with
        same class label, negatives are prototypes with different label.
        """
        if proto_matrix is None:
            return torch.tensor(0.0, device=self.device)
        P, D = proto_matrix.shape
        # first normalize
        x = F.normalize(proto_matrix, dim=1)
        sim = torch.mm(x, x.t())
        
        # Select class identity based on different prototype modes
        if use_unified:
            # For aligned unified prototypes, use aligned_unified_proto_class_identity
            if hasattr(self, "aligned_unified_proto_class_identity") and self.aligned_unified_proto_class_identity is not None:
                class_id = self.aligned_unified_proto_class_identity.to(proto_matrix.device)
            elif hasattr(self, "unified_proto_class_identity") and self.unified_proto_class_identity is not None:
                class_id = self.unified_proto_class_identity.to(proto_matrix.device)
            else:
                return torch.tensor(0.0, device=self.device)
        elif not use_unified:
            # If multi-level, we might have separate class identity lists,
            # or a single self.graph_proto_class_identity if single-level.
            # We'll check whichever is available:
            if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                # It's trickier, so let's skip or assume final layer only
                # for demonstration, we won't do the multi-layer identity
                pass

            if hasattr(self, "graph_proto_class_identity") and self.graph_proto_class_identity is not None:
                class_id = self.graph_proto_class_identity.to(proto_matrix.device)
            else:
                # no class identity => skip
                return torch.tensor(0.0, device=self.device)
        else:
            # no class identity => skip
            return torch.tensor(0.0, device=self.device)

        # same-class mask => dot product over row i, col j
        # i class => class_id[i], j class => class_id[j]
        # we want to see if they share the same class
        same_class = (class_id @ class_id.T) > 0  # shape [P,P], True if share any class
        # separate them as positives vs negatives
        # do a margin-based approach or a simple "like InfoNCE"
        # do a margin approach: we want sim_i_neg < sim_i_pos
        # sum up max(0, sim_i_neg - sim_i_pos + margin).
        # hyperparam margin=0.5
        margin = 0.5
        # gather positives
        pos_mask = same_class
        neg_mask = ~same_class
        # We'll pick mean of max(0, sim_neg - sim_pos + margin)
        # This can be large. For simplicity, let's do a naive approach:
        sim_pos = sim[pos_mask]
        sim_neg = sim[neg_mask]
        if len(sim_pos) == 0 or len(sim_neg) == 0:
            return torch.tensor(0.0, device=self.device)
        # we can do a difference in means
        pos_mean = sim_pos.mean()
        neg_mean = sim_neg.mean()
        # want pos_mean > neg_mean + margin => penalty = max(0, neg_mean - pos_mean + margin)
        loss_val = F.relu(neg_mean - pos_mean + margin)
        return loss_val
    
    def _compute_prototype_alignment_loss(self, aligned_graph_proto, aligned_text_proto, unified_proto):
        if aligned_graph_proto is None or aligned_text_proto is None or unified_proto is None:
            return torch.tensor(0.0, device=self.device)
            
        graph_to_unified_loss = F.mse_loss(aligned_graph_proto, unified_proto.detach())
        
        text_to_unified_loss = F.mse_loss(aligned_text_proto, unified_proto.detach())

        graph_text_alignment_loss = F.mse_loss(aligned_graph_proto, aligned_text_proto)
        
        if self.enable_OT_alignment and SCIPY_AVAILABLE:
            P = aligned_graph_proto.size(0)
            cost_matrix = torch.zeros(P, P, device=self.device)
            for i in range(P):
                for j in range(P):
                    cost_matrix[i, j] = F.mse_loss(aligned_graph_proto[i], aligned_text_proto[j], reduction='none').mean()
            
            cost_matrix_np = cost_matrix.detach().cpu().numpy()
            row_idx, col_idx = linear_sum_assignment(cost_matrix_np)
            
            hungarian_loss = cost_matrix[row_idx, col_idx].mean()
            
            total_alignment_loss = (
                0.3 * graph_to_unified_loss + 
                0.3 * text_to_unified_loss + 
                0.2 * graph_text_alignment_loss +
                0.2 * hungarian_loss
            )
        else:
            total_alignment_loss = (
                0.4 * graph_to_unified_loss + 
                0.4 * text_to_unified_loss + 
                0.2 * graph_text_alignment_loss
            )
        
        return self.proto_alignment_alpha * total_alignment_loss
    
    def _inter_class_prototype_contrastive(self, unified_proto_vectors, proto_class_identity):

        if unified_proto_vectors is None or proto_class_identity is None:
            return torch.tensor(0.0, device=self.device)
            
        normalized_protos = F.normalize(unified_proto_vectors, dim=1)  # [P, D]
        
        proto_sim_matrix = torch.mm(normalized_protos, normalized_protos.t())  # [P, P]
        
        class_id = proto_class_identity.to(unified_proto_vectors.device)
        
        if self.task_type == "classification":
            same_class_mask = (class_id @ class_id.T) > 0  # [P, P], True if same class
        else:
            P = unified_proto_vectors.size(0)
            
            same_class_mask = self._kmeans_prototype_clustering(
                unified_proto_vectors, n_clusters=2
            )
            
        diff_class_mask = ~same_class_mask  # [P, P], True if different class
        
        diag_mask = torch.eye(proto_sim_matrix.size(0), device=self.device).bool()
        same_class_mask = same_class_mask & (~diag_mask)
        diff_class_mask = diff_class_mask & (~diag_mask)
        
        if same_class_mask.sum() > 0:
            intra_class_sim = proto_sim_matrix[same_class_mask]  # Intra-class similarity
        else:
            intra_class_sim = torch.tensor([], device=self.device)
            
        if diff_class_mask.sum() > 0:
            inter_class_sim = proto_sim_matrix[diff_class_mask]  # Inter-class similarity
        else:
            inter_class_sim = torch.tensor([], device=self.device)
        
        margin = 0.5
        contrastive_loss = 0.0
        
        if len(intra_class_sim) > 0 and len(inter_class_sim) > 0:
            intra_mean = intra_class_sim.mean()
            inter_mean = inter_class_sim.mean()
            contrastive_loss = F.relu(inter_mean - intra_mean + margin)
            
        elif len(inter_class_sim) > 0:
            contrastive_loss = inter_class_sim.mean()
            
        if len(intra_class_sim) > 0 and len(inter_class_sim) > 0:
            temperature = 0.1
            infonce_loss = 0.0
            valid_anchors = 0
            
            for i in range(proto_sim_matrix.size(0)):
                same_class_indices = same_class_mask[i].nonzero(as_tuple=True)[0]
                diff_class_indices = diff_class_mask[i].nonzero(as_tuple=True)[0]
                
                if len(same_class_indices) > 0 and len(diff_class_indices) > 0:
                    # Take the most similar same-class prototype as positive
                    pos_sim = proto_sim_matrix[i, same_class_indices].max()
                    neg_sims = proto_sim_matrix[i, diff_class_indices]
                    
                    # InfoNCE
                    pos_exp = torch.exp(pos_sim / temperature)
                    neg_exp = torch.exp(neg_sims / temperature).sum()
                    infonce_loss += -torch.log(pos_exp / (pos_exp + neg_exp + 1e-8))
                    valid_anchors += 1
            
            if valid_anchors > 0:
                infonce_loss = infonce_loss / valid_anchors
                contrastive_loss += 0.5 * infonce_loss  # Combine margin loss and InfoNCE
        
        return contrastive_loss

    def _kmeans_prototype_clustering(self, prototype_vectors, n_clusters=2):

        P = prototype_vectors.size(0)

        if P < n_clusters:
            same_class_mask = torch.eye(P, device=prototype_vectors.device).bool()
            return same_class_mask

        x = prototype_vectors.detach().float()
        x = self._finite(x, "x")
        n_clusters = max(1, min(int(n_clusters), P))
        if n_clusters == 1:
            cluster_labels = torch.zeros(P, device=prototype_vectors.device, dtype=torch.long)
        else:
            with torch.no_grad():
                first = torch.tensor([0], device=x.device, dtype=torch.long)
                dist_to_first = ((x - x[0:1]) ** 2).sum(dim=1)
                if n_clusters == 2:
                    center_idx = torch.cat([first, dist_to_first.argmax().view(1)], dim=0)
                else:
                    center_idx = torch.linspace(0, P - 1, steps=n_clusters, device=x.device).round().long()
                centers = x.index_select(0, center_idx).clone()
                cluster_labels = torch.zeros(P, device=x.device, dtype=torch.long)

                for _ in range(10):
                    dist = ((x.unsqueeze(1) - centers.unsqueeze(0)) ** 2).sum(dim=-1)
                    new_labels = dist.argmin(dim=1)
                    new_centers = centers.clone()
                    for cid in range(n_clusters):
                        mask = new_labels == cid
                        if mask.any():
                            new_centers[cid] = x[mask].mean(dim=0)
                        else:
                            farthest = dist.min(dim=1).values.argmax()
                            new_centers[cid] = x[farthest]
                    if torch.equal(new_labels, cluster_labels):
                        centers = new_centers
                        break
                    cluster_labels = new_labels
                    centers = new_centers

        same_class_mask = (cluster_labels.unsqueeze(0) == cluster_labels.unsqueeze(1))

        if hasattr(self, 'prototype_centers') and not hasattr(self, '_clustering_printed'):
            centers = self.prototype_centers.cpu().numpy()
            print(f"\n🔍 K-means prototype clustering results:")
            for cluster_id in range(n_clusters):
                cluster_indices = (cluster_labels.cpu() == cluster_id).nonzero().flatten()
                cluster_centers = centers[cluster_indices]
                print(f"    Class {cluster_id}: Prototype {cluster_indices.tolist()}, "
                      f"Centers {cluster_centers.tolist()}")
            self._clustering_printed = True
        
        return same_class_mask

    def merge_prototypes_if_needed(self, threshold=0.5):

        if not self.enable_proto_merging:
            return

        if self.use_unified_prototypes:
            if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                self._merge_unified_protos_multi_level(threshold)
            else:
                self._merge_unified_protos_single_level(threshold)
        else:
            if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                self._merge_protos_multi_level(threshold)
            else:
                self._merge_protos_single_level(threshold)

    def _merge_protos_multi_level(self, threshold):
        # We have graph_proto_vectors_list and text_proto_vectors_list
        # If either is None, fallback to single side merges
        if self.multi_modal_union_merge and self.enable_modal_proto_alignment and (self.text_proto_vectors_list is not None):
            Lg = len(self.graph_proto_vectors_list)
            Lt = len(self.text_proto_vectors_list)
            L = min(Lg, Lt)
            for i in range(L):
                self._multi_modal_union_merge(self.graph_proto_vectors_list, self.text_proto_vectors_list, i, threshold)
        else:
            # fallback to single merges in each layer
            for i in range(len(self.graph_proto_vectors_list)):
                self._merge_prototypes_in_matrix(self.graph_proto_vectors_list, i, threshold)
            if self.enable_modal_proto_alignment and self.text_proto_vectors_list is not None:
                for i in range(len(self.text_proto_vectors_list)):
                    self._merge_prototypes_in_matrix(self.text_proto_vectors_list, i, threshold)

    def _merge_protos_single_level(self, threshold):
        # We have self.graph_proto_vectors and self.text_proto_vectors possibly
        if self.multi_modal_union_merge and self.enable_modal_proto_alignment and (self.text_proto_vectors is not None):
            self._multi_modal_union_merge_single(threshold)
        else:
            # fallback single merges
            if self.graph_proto_vectors is not None:
                self._merge_prototypes_in_matrix_single(self.graph_proto_vectors, threshold)
            if self.enable_modal_proto_alignment and (self.text_proto_vectors is not None):
                self._merge_prototypes_in_matrix_single(self.text_proto_vectors, threshold)

    def _multi_modal_union_merge_single(self, threshold):
        """
        Merge prototypes if the distance in graph_proto_vectors < threshold
        AND the distance in text_proto_vectors < threshold (for the same index).
        We assume same shape => same # of prototypes, same ordering. Then we
        unify them if they are close in both spaces.
        """
        g_protos = self.graph_proto_vectors.data.clone()
        t_protos = self.text_proto_vectors.data.clone()

        keep_indices = list(range(g_protos.size(0)))
        merged = False
        i = 0
        while i < len(keep_indices):
            j = i + 1
            while j < len(keep_indices):
                idx_i = keep_indices[i]
                idx_j = keep_indices[j]
                dist_g = torch.norm(g_protos[idx_i] - g_protos[idx_j], p=2).item()
                dist_t = torch.norm(t_protos[idx_i] - t_protos[idx_j], p=2).item()
                if dist_g < threshold and dist_t < threshold:
                    new_vec_g = 0.5 * (g_protos[idx_i] + g_protos[idx_j])
                    new_vec_t = 0.5 * (t_protos[idx_i] + t_protos[idx_j])
                    g_protos[idx_i] = new_vec_g
                    t_protos[idx_i] = new_vec_t
                    keep_indices.pop(j)
                    merged = True
                else:
                    j += 1
            i += 1
        if merged:
            g_final = g_protos[keep_indices, :]
            t_final = t_protos[keep_indices, :]
            self.graph_proto_vectors.data = g_final
            self.text_proto_vectors.data = t_final

    def _multi_modal_union_merge(self, graph_proto_list, text_proto_list, layer_idx, threshold):
        """
        Merge prototypes in layer_idx for both graph and text if both distances < threshold.
        """
        g_protos = graph_proto_list[layer_idx].data.clone()
        t_protos = text_proto_list[layer_idx].data.clone()

        keep_indices = list(range(g_protos.size(0)))
        merged = False
        i = 0
        while i < len(keep_indices):
            j = i + 1
            while j < len(keep_indices):
                idx_i = keep_indices[i]
                idx_j = keep_indices[j]
                dist_g = torch.norm(g_protos[idx_i] - g_protos[idx_j], p=2).item()
                dist_t = torch.norm(t_protos[idx_i] - t_protos[idx_j], p=2).item()
                if dist_g < threshold and dist_t < threshold:
                    new_vec_g = 0.5 * (g_protos[idx_i] + g_protos[idx_j])
                    new_vec_t = 0.5 * (t_protos[idx_i] + t_protos[idx_j])
                    g_protos[idx_i] = new_vec_g
                    t_protos[idx_i] = new_vec_t
                    keep_indices.pop(j)
                    merged = True
                else:
                    j += 1
            i += 1
        if merged:
            g_protos_final = g_protos[keep_indices, :]
            t_protos_final = t_protos[keep_indices, :]
            graph_proto_list[layer_idx] = nn.Parameter(g_protos_final)
            text_proto_list[layer_idx] = nn.Parameter(t_protos_final)

    def _merge_prototypes_in_matrix(self, proto_list, layer_idx, threshold):
        protos = proto_list[layer_idx].data.clone()
        keep_indices = list(range(protos.size(0)))
        merged = False
        i = 0
        while i < len(keep_indices):
            j = i + 1
            while j < len(keep_indices):
                idx_i = keep_indices[i]
                idx_j = keep_indices[j]
                dist_ij = torch.norm(protos[idx_i] - protos[idx_j], p=2).item()
                if dist_ij < threshold:
                    new_vec = 0.5 * (protos[idx_i] + protos[idx_j])
                    protos[idx_i] = new_vec
                    keep_indices.pop(j)
                    merged = True
                else:
                    j += 1
            i += 1
        if merged:
            new_protos = protos[keep_indices, :]
            proto_list[layer_idx] = nn.Parameter(new_protos)

    def _merge_prototypes_in_matrix_single(self, proto_matrix, threshold):
        protos = proto_matrix.data.clone()
        keep_indices = list(range(protos.size(0)))
        merged = False
        i = 0
        while i < len(keep_indices):
            j = i + 1
            while j < len(keep_indices):
                idx_i = keep_indices[i]
                idx_j = keep_indices[j]
                dist_ij = torch.norm(protos[idx_i] - protos[idx_j], p=2).item()
                if dist_ij < threshold:
                    new_vec = 0.5 * (protos[idx_i] + protos[idx_j])
                    protos[idx_i] = new_vec
                    keep_indices.pop(j)
                    merged = True
                else:
                    j += 1
            i += 1
        if merged:
            new_protos = protos[keep_indices, :]
            proto_matrix.data = new_protos
    
    def _merge_unified_protos_single_level(self, threshold):
        if self.unified_proto_vectors is None:
            return
        self._merge_prototypes_in_matrix_single(self.unified_proto_vectors, threshold)
    
    def _merge_unified_protos_multi_level(self, threshold):
        if self.unified_proto_vectors_list is None:
            return
        for i in range(len(self.unified_proto_vectors_list)):
            self._merge_prototypes_in_matrix(self.unified_proto_vectors_list, i, threshold)

    def get_top_k_prototypes(self, x, k=5, prototype_type="unified", layer_idx=-1):
        """
        Return top-k closest prototypes for input embedding x.
        If multi-level proto, use layer_idx. If single-level, ignore layer_idx.
        prototype_type: "unified", "graph", or "text"
        """
        if self.use_unified_prototypes and prototype_type == "unified":
            if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                if layer_idx<0 or layer_idx>=len(self.unified_proto_vectors_list):
                    layer_idx = len(self.unified_proto_vectors_list)-1
                current_vecs = self.unified_proto_vectors_list[layer_idx]
            else:
                current_vecs = self.unified_proto_vectors
        elif not self.use_unified_prototypes:
            if prototype_type=="graph":
                if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                    if layer_idx<0 or layer_idx>=len(self.graph_proto_vectors_list):
                        layer_idx = len(self.graph_proto_vectors_list)-1
                    current_vecs = self.graph_proto_vectors_list[layer_idx]
                else:
                    current_vecs = self.graph_proto_vectors
            else:
                if not self.enable_modal_proto_alignment:
                    raise ValueError("No text prototypes available.")
                if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                    if layer_idx<0 or layer_idx>=len(self.text_proto_vectors_list):
                        layer_idx = len(self.text_proto_vectors_list)-1
                    current_vecs = self.text_proto_vectors_list[layer_idx]
                else:
                    current_vecs = self.text_proto_vectors
        else:
            raise ValueError(f"Invalid prototype_type '{prototype_type}' for current configuration")

        xp = torch.mm(x, current_vecs.t())
        x2 = torch.sum(x**2, dim=1, keepdim=True)
        p2 = torch.sum(current_vecs**2, dim=1).view(1, -1)
        distance = -2.0*xp + x2 + p2
        topk_vals, topk_idx = torch.topk(-distance, k=k, dim=1)
        return topk_idx, -topk_vals
