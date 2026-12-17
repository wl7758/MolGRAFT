import torch
from core.audit import finite as audit_finite
from core.layer_aggregation import aggregate_layer_logits
from models.atom_readout import atom_readout
from models.token_attention import token_attention
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GINConv, GCNConv, GATConv, TransformerConv,
    global_mean_pool
)
from torch_geometric.utils import to_dense_batch

# MolMCL (multi-channel) graph encoder
try:
    from models.molmcl_graph_encoder import MolMCLGraphEncoder
except Exception:
    MolMCLGraphEncoder = None
from torch.nn import TransformerEncoder, TransformerEncoderLayer, MultiheadAttention

def _ensure_batch_first_text(x: torch.Tensor) -> torch.Tensor:
    # Accept [B,E] -> [B,1,E], [S,B,E] -> [B,S,E]
    if x.dim() == 2:
        return x.unsqueeze(1)
    if x.dim() == 3 and x.size(0) != x.size(1):  # heuristic: if first dim is seq
        # If looks like [S,B,E], transpose
        # We consider [B,S,E] as desired when batch dimension is first
        # If batch is second dim, transpose to [B,S,E]
        # [S,B,E] -> [B,S,E]
        return x.transpose(0, 1)
    return x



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
        enable_text_input_projection: bool = False,
        text_input_projection_dim: int = 256,
        output_dim: int = None,
        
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
        molmcl_freeze_encoder: bool = False,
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
        enable_inter_class_contrastive=True,  # Enable inter-class prototype contrastive learning
        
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
        enable_cross_attention=None,
        multi_step_cross_attn=True,
        enable_multi_round_attn=True,
        multi_round_steps=2,
        cross_modal_update_scale=1.0,
        graph_to_text_update_scale=None,
        text_to_graph_update_scale=None,
        cross_attention_granularity="pooled",
        strict_token_cross_attention=False,

        # gating across GNN layers
        enable_gating=True,
        # multi-layer supervision
        enable_multilayer_supervision=True,
        layer_classif_weights=None,
        enable_learnable_layer_aggregation=True,
        prediction_graph_source="cross",
        prediction_gate_hidden_dim=128,
        prediction_gate_init=0.1,
        enable_descriptor_fusion_branch=False,
        descriptor_fusion_dim=0,
        descriptor_fusion_hidden_dim=128,
        descriptor_fusion_dropout=0.1,
        descriptor_fusion_mode="correction",
        descriptor_fusion_gate_init=0.1,
        descriptor_fusion_scale=0.5,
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
        ablation_mode: str = "full",
        concat_fusion_ablation: bool = False,
        **kwargs
    ):
        super().__init__()
        self.token_cache = None
        self.atom_scale = 0.0
        self.structural_prototype = None

        # Backward/forward compatibility for main.py/config.yaml
        if enable_cross_attention is not None:
            use_cross_attention = bool(enable_cross_attention)
        if output_dim is not None and num_classes is None and str(task_type).lower() in ["classification", "multilabel_classification"]:
            num_classes = int(output_dim)

        # Task type validation and parameter setting
        self.task_type = task_type.lower()
        assert self.task_type in ["classification", "multilabel_classification", "regression"], \
            f"task_type must be 'classification'/'multilabel_classification' or 'regression', got {task_type}"

        if self.task_type == "multilabel_classification":
            # treat multilabel as classification with output_dim = num_tasks
            self.task_type = "classification"
            
        if self.task_type == "classification":
            assert num_classes is not None, "num_classes must be provided for classification tasks"
            self.num_classes = num_classes
            self.num_targets = num_classes  # Compatibility
            self.num_proto_per_class = num_proto_per_class
            self.total_prototypes = num_classes * num_proto_per_class
            self.output_dim = num_classes
            self.use_discrete_prototypes = True
            
        elif self.task_type == "regression":
            assert num_targets is not None, "num_targets must be provided for regression tasks"
            assert num_prototypes is not None, "num_prototypes must be provided for regression tasks"
            assert value_range is not None, "value_range must be provided for regression tasks"
            
            self.num_targets = num_targets
            self.num_prototypes = num_prototypes
            self.total_prototypes = num_prototypes
            self.output_dim = num_targets
            self.value_range = value_range
            self.similarity_tolerance = similarity_tolerance
            self.use_discrete_prototypes = False
            
            # Create prototype centers for regression tasks
            self._create_regression_prototype_centers()
            
            # Compatibility variables
            self.num_classes = num_prototypes  # Used for compatibility with existing code
            self.num_proto_per_class = 1
        
        self.gnn_type = gnn_type.lower()
        self.device = device
        self.gnn_hidden_dims = gnn_hidden_dims
        self.text_hidden_dim = text_hidden_dim
        self.text_num_layers = text_num_layers
        self.ablation_mode = str(ablation_mode).lower() if ablation_mode is not None else "full"
        if self.ablation_mode not in {"full", "graph_only", "text_only"}:
            self.ablation_mode = "full"
        self.concat_fusion_ablation = bool(concat_fusion_ablation)
        if self.concat_fusion_ablation:
            print("[INFO] Fusion ablation active: concat")
        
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
        
        self.local_use_unified = use_unified_prototypes
        self.fusion_hidden_dim = fusion_hidden_dim if fusion_hidden_dim is not None else max(gnn_hidden_dims[-1], text_hidden_dim)
        
        # Alignment unified prototypes configuration
        self.local_use_alignment_unified = use_alignment_unified_prototypes
        self.alignment_hidden_dim = alignment_hidden_dim if alignment_hidden_dim is not None else max(gnn_hidden_dims[-1], text_hidden_dim)
        self.local_enable_inter_class_contrastive = enable_inter_class_contrastive

        self.use_multi_level_proto = use_multi_level_proto
        self.separate_protos_for_each_layer = separate_protos_for_each_layer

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
        self.cross_attention_granularity = str(cross_attention_granularity or "pooled").strip().lower()
        if self.cross_attention_granularity in {"token", "tokens", "node", "nodes", "normal"}:
            self.cross_attention_granularity = "token"
        elif self.cross_attention_granularity in {"vector", "global"}:
            self.cross_attention_granularity = "pooled"
        elif self.cross_attention_granularity != "pooled":
            raise ValueError(
                "cross_attention_granularity must be 'pooled' or 'token', "
                f"got {cross_attention_granularity!r}"
            )
        self.strict_token_cross_attention = bool(strict_token_cross_attention)
        if self.cross_attention_granularity == "token":
            print("[INFO] Cross-attention ablation active: token/node-level")

        self.enable_gating = enable_gating
        self.enable_multilayer_supervision = enable_multilayer_supervision
        self.layer_classif_weights = layer_classif_weights
        if enable_multilayer_supervision and (not enable_learnable_layer_aggregation or layer_classif_weights is not None):
            raise ValueError("Multilayer prediction now requires learnable softmax aggregation; remove fixed layer weights")
        self.enable_learnable_layer_aggregation = True
        self.prediction_graph_source = str(prediction_graph_source or "cross").strip().lower()
        self.prediction_gate_hidden_dim = max(1, int(prediction_gate_hidden_dim))
        self.prediction_gate_init = float(prediction_gate_init)
        self.enable_descriptor_fusion_branch = bool(enable_descriptor_fusion_branch) and self.ablation_mode == 'full'
        self.descriptor_fusion_dim = max(0, int(descriptor_fusion_dim or 0))
        self.descriptor_fusion_hidden_dim = max(1, int(descriptor_fusion_hidden_dim))
        self.descriptor_fusion_dropout = float(descriptor_fusion_dropout)
        self.descriptor_fusion_mode = str(descriptor_fusion_mode or "correction").strip().lower()
        self.descriptor_fusion_gate_init = float(descriptor_fusion_gate_init)
        self.descriptor_fusion_scale = float(descriptor_fusion_scale)
        self.enable_cross_layer_consistency = enable_cross_layer_consistency
        self.cross_layer_alpha = cross_layer_alpha

        self.enable_proto_merging = enable_proto_merging
        self.multi_modal_union_merge = multi_modal_union_merge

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

        # Build GNN layers / encoder
        self.molmcl_encoder = None
        self.molmcl_layer_projs = None
        self.molmcl_layer_map = None

        if str(self.gnn_type).lower().startswith("molmcl"):
            if MolMCLGraphEncoder is None:
                raise ImportError("MolMCLGraphEncoder import failed. Please check models/molmcl_graph_encoder.py")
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

            if molmcl_checkpoint:
                try:
                    self.molmcl_encoder.load_pretrained(molmcl_checkpoint, map_location=device, strict=False)
                    print(f"[INFO] Loaded MolMCL checkpoint: {molmcl_checkpoint}")
                except Exception as e:
                    print(f"[WARN] Failed to load MolMCL checkpoint '{molmcl_checkpoint}': {e}")
            else:
                print("[WARN] gnn_type=molmcl but molmcl_checkpoint is None. Using randomly initialized MolMCL encoder.")

            if bool(molmcl_freeze_aggr):
                try:
                    self.molmcl_encoder.freeze_aggr_module()
                except Exception:
                    pass
            if bool(molmcl_freeze_encoder):
                for p in self.molmcl_encoder.parameters():
                    p.requires_grad_(False)
                print("[INFO] MolMCL encoder frozen")

            self.molmcl_layer_projs = nn.ModuleList()
            for dim in gnn_hidden_dims:
                if int(dim) == int(molmcl_emb_dim):
                    self.molmcl_layer_projs.append(nn.Identity())
                else:
                    self.molmcl_layer_projs.append(nn.Linear(int(molmcl_emb_dim), int(dim)))

            src_L = int(molmcl_num_layer)
            tgt_L = len(gnn_hidden_dims)
            if tgt_L <= 1:
                self.molmcl_layer_map = [src_L - 1]
            else:
                self.molmcl_layer_map = [int(round(i * (src_L - 1) / (tgt_L - 1))) for i in range(tgt_L)]

            self.gnn_layers = nn.ModuleList([nn.Identity() for _ in gnn_hidden_dims])
        else:
            self.gnn_layers = self._build_gnn_layers(gnn_input_dim, gnn_hidden_dims)
        
        # Validate and setup interaction configuration
        self._validate_and_setup_interaction_config()
        
                # Text input projection (SciBERT-style high-dim embeddings) - keep upstream text encoding unchanged
        # use settings from __init__
# Initialize other components
        # ---- SciBERT text embedding compatibility (safe defaults) ----
        # Some entrypoints don't pass these kwargs; define them before building layers.
        if not hasattr(self, 'enable_text_input_projection'):
            # Enable projection by default when text_input_dim > text_hidden_dim (e.g., SciBERT 768 -> 256)
            self.enable_text_input_projection = (int(text_input_dim) > int(text_hidden_dim))
        if not hasattr(self, 'text_input_projection_dim'):
            self.text_input_projection_dim = int(min(int(text_input_dim), int(text_hidden_dim)))

        self._initialize_components(gnn_hidden_dims, text_input_dim, text_hidden_dim, num_heads, dropout, text_num_layers)
        
        # Initialize fusion components for unified prototypes
        if self.local_use_unified:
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
                        nn.BatchNorm1d(dim)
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

    def _initialize_components(self, gnn_hidden_dims, text_input_dim, text_hidden_dim, num_heads, dropout, text_num_layers):
        # gating
        if self.enable_gating:
            self.gate_params = nn.ParameterList()
            for _ in range(len(gnn_hidden_dims) - 1):
                p = nn.Parameter(torch.tensor([0.5]), requires_grad=True)
                self.gate_params.append(p)

        # Text input projection (keep SciBERT-style high-dim embeddings without changing upstream encoding)
        # use settings from __init__
        eff_text_in_dim = int(getattr(self, 'text_input_projection_dim', int(text_input_dim))) if bool(getattr(self, 'enable_text_input_projection', False)) else int(text_input_dim)
        self.text_input_proj = nn.Linear(int(text_input_dim), eff_text_in_dim) if self.enable_text_input_projection else nn.Identity()

        # Build multi-layer text encoders
        self.text_fc_in = nn.Linear(eff_text_in_dim, text_hidden_dim)
        self.text_encoders = nn.ModuleList()
        for _ in range(text_num_layers):
            layer_i = TransformerEncoderLayer(
                d_model=text_hidden_dim,
                nhead=num_heads,
                dim_feedforward=4 * text_hidden_dim,
                dropout=dropout,
                activation="relu"
            , batch_first=True)
            self.text_encoders.append(TransformerEncoder(layer_i, num_layers=1))

        # Build cross-attn modules
        self.graph_to_text_attn_layers = nn.ModuleList()
        self.text_to_graph_attn_layers = nn.ModuleList()
        self.graph_proj_for_text = nn.ModuleList()
        self.text_proj_for_graph = nn.ModuleList()

        for layer_i, dim in enumerate(gnn_hidden_dims):
            self.graph_to_text_attn_layers.append(
                MultiheadAttention(embed_dim=text_hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
            )
            self.text_to_graph_attn_layers.append(
                MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
            )
            self.graph_proj_for_text.append(nn.Linear(dim, text_hidden_dim, bias=False))
            self.text_proj_for_graph.append(nn.Linear(text_hidden_dim, dim, bias=False))

        # Build hierarchical prototypes
        self.epsilon = 1e-4

        if self.local_use_alignment_unified:
            self.graph_proto_vectors_list = None
            self.graph_proto_vectors = None
            self.graph_proto_class_identity_list = None
            self.text_proto_vectors_list = None
            self.text_proto_vectors = None
            self.text_proto_class_identity_list = None
        elif not self.local_use_unified:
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
        for layer_i, dim in enumerate(gnn_hidden_dims):
            self.layer_classifiers.append(nn.Linear(dim, self.output_dim))
        self.raw_layer_classifiers = nn.ModuleList()
        self.raw_cross_logit_gates = nn.ModuleList()
        use_dual_head_gate = self.prediction_graph_source in {
            "dual_head_gate",
            "gated_logits",
            "raw_cross_logit_gate",
        }
        gate_init = min(max(float(self.prediction_gate_init), 1e-4), 1.0 - 1e-4)
        for dim in gnn_hidden_dims:
            if use_dual_head_gate:
                self.raw_layer_classifiers.append(nn.Linear(int(dim), self.output_dim))
                gate = nn.Sequential(
                    nn.Linear(2 * int(dim), self.prediction_gate_hidden_dim),
                    nn.ReLU(),
                    nn.Linear(self.prediction_gate_hidden_dim, self.output_dim),
                    nn.Sigmoid(),
                )
                nn.init.constant_(gate[-2].bias, float(torch.logit(torch.tensor(gate_init))))
                self.raw_cross_logit_gates.append(gate)
            else:
                self.raw_layer_classifiers.append(nn.Identity())
                self.raw_cross_logit_gates.append(nn.Identity())
        self.text_layer_classifiers = nn.ModuleList()
        for _ in enumerate(gnn_hidden_dims):
            self.text_layer_classifiers.append(nn.Linear(text_hidden_dim, self.output_dim))

        if self.enable_descriptor_fusion_branch and self.descriptor_fusion_dim > 0:
            desc_hidden = max(1, int(self.descriptor_fusion_hidden_dim))
            self.descriptor_fusion_encoder = nn.Sequential(
                nn.Linear(int(self.descriptor_fusion_dim), desc_hidden),
                nn.ReLU(),
                nn.Dropout(p=float(self.descriptor_fusion_dropout)),
                nn.Linear(desc_hidden, desc_hidden),
                nn.ReLU(),
            )
            self.descriptor_fusion_head = nn.Linear(desc_hidden, self.output_dim)
            self.descriptor_fusion_gate = nn.Linear(desc_hidden, self.output_dim)
            gate_init = min(max(float(self.descriptor_fusion_gate_init), 1e-4), 1.0 - 1e-4)
            nn.init.constant_(self.descriptor_fusion_gate.bias, float(torch.logit(torch.tensor(gate_init))))
        else:
            self.descriptor_fusion_encoder = None
            self.descriptor_fusion_head = None
            self.descriptor_fusion_gate = None
        if self.enable_learnable_layer_aggregation:
            self.layer_aggregation_logits = nn.Parameter(torch.zeros(len(gnn_hidden_dims), dtype=torch.float32))
        else:
            self.layer_aggregation_logits = None
        self.raw_cross_prediction_gates = nn.ModuleList()
        self.raw_cross_prediction_projs = nn.ModuleList()
        for dim in gnn_hidden_dims:
            if self.prediction_graph_source in {"gate", "gated", "gated_raw_cross", "raw_cross_gate"}:
                gate = nn.Sequential(
                    nn.Linear(2 * int(dim), self.prediction_gate_hidden_dim),
                    nn.ReLU(),
                    nn.Linear(self.prediction_gate_hidden_dim, int(dim)),
                    nn.Sigmoid(),
                )
                nn.init.constant_(gate[-2].bias, float(torch.logit(torch.tensor(gate_init))))
                self.raw_cross_prediction_gates.append(gate)
            else:
                self.raw_cross_prediction_gates.append(nn.Identity())
            if self.prediction_graph_source in {"concat", "concat_raw_cross", "raw_cross_concat"}:
                self.raw_cross_prediction_projs.append(nn.Linear(2 * int(dim), int(dim)))
            else:
                self.raw_cross_prediction_projs.append(nn.Identity())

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
        if self.task_type == "classification":
            proto_identity = torch.zeros(num_prototypes, output_classes)
            for j in range(num_prototypes):
                proto_identity[j, j // self.num_proto_per_class] = 1
            return proto_identity
        else:
            proto_identity = torch.zeros(num_prototypes, num_prototypes)
            for i in range(num_prototypes):
                proto_identity[i, i] = 1 
            return proto_identity

    def forward(
        self,
        batch_data,
        text_data,
        labels=None,
        descriptor_data=None,
        return_alignment_loss=False,
        return_contrastive_loss=False,
        return_multilayer_logits=False,
        return_features=False,
        return_paper_losses=False,
        **kwargs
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
        if ablation_mode != 'text_only':
            audit_finite(batch_data.x, 'graph input', self)
        if ablation_mode != 'graph_only' and torch.is_tensor(text_data):
            audit_finite(text_data, 'text input', self)
        # 1) Encode text (strict graph_only disables real text features)
        if ablation_mode == "graph_only":
            _bs = int(text_data.size(0)) if (text_data is not None and hasattr(text_data, "size") and text_data.dim() > 0) else int(batch_data.batch.max().item()) + 1
            text_emb_list = [torch.zeros((_bs, self.text_hidden_dim), device=self.device) for _ in range(len(self.gnn_layers))]
        else:
            text_emb_list = self._encode_text_multi_layers(text_data)

        local_use_cross_attention = bool(self.local_use_cross_attention) and (ablation_mode == "full") and (not self.concat_fusion_ablation)
        local_use_alignment_unified = bool(self.local_use_alignment_unified) and (ablation_mode == "full")
        local_use_unified = bool(self.local_use_unified) and (ablation_mode == "full")
        local_enable_modal_proto_alignment = bool(self.local_enable_modal_proto_alignment) and (ablation_mode == "full")
        local_enable_inter_class_contrastive = bool(self.local_enable_inter_class_contrastive) and (ablation_mode == "full")

        cache_interpret = kwargs.get("cache_interpret", False)

        # 2) GNN pass
        node_features = batch_data.x
        edge_index, batch_idx = batch_data.edge_index, batch_data.batch

        layer_graph_emb_list = []
        raw_layer_graph_emb_list = []
        layer_text_emb_list = []

        alignment_loss_total = torch.tensor(0.0, device=self.device)
        contrast_loss_total = torch.tensor(0.0, device=self.device)
        cross_layer_loss_total = torch.tensor(0.0, device=self.device)

        all_layer_logits = []
        readout_keys = {}
        prev_graph_emb = None

        # ---- Graph encoder pass ----
        if ablation_mode == 'text_only':
            for i, dim in enumerate(self.gnn_hidden_dims):
                text_i = text_emb_list[self.layer_mapping[i]]
                graph_i = text_i.new_zeros((text_i.size(0), dim))
                layer_graph_emb_list.append(graph_i)
                raw_layer_graph_emb_list.append(graph_i)
                layer_text_emb_list.append(text_i)
        elif str(self.gnn_type).lower().startswith("molmcl") and (self.molmcl_encoder is not None):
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
                raise RuntimeError("MolMCL encoder returned graph_rep=None. Please check MolMCLGraphEncoder.")

            if layer_graph_reps_src is None:
                layer_graph_reps_src = [graph_rep_comp for _ in range(max(1, int(getattr(self.molmcl_encoder, "num_layer", 1))))]

            for i in range(len(self.gnn_layers)):
                src_idx = -1
                if self.molmcl_layer_map is not None and i < len(self.molmcl_layer_map):
                    src_idx = int(self.molmcl_layer_map[i])

                if i == len(self.gnn_layers) - 1:
                    rep_i = graph_rep_comp
                else:
                    if 0 <= src_idx < len(layer_graph_reps_src):
                        rep_i = layer_graph_reps_src[src_idx]
                    else:
                        rep_i = layer_graph_reps_src[-1]

                graph_emb_i = self.molmcl_layer_projs[i](rep_i) if self.molmcl_layer_projs is not None else rep_i

                graph_tokens_i = None
                graph_token_mask_i = None
                nf = None
                if layer_node_reps_src is not None:
                    try:
                        nf = layer_node_reps_src[src_idx] if (0 <= src_idx < len(layer_node_reps_src)) else layer_node_reps_src[-1]
                    except Exception:
                        nf = None
                if nf is not None and (text_inputs is not None or self.cross_attention_granularity == "token"):
                    node_tokens = self.molmcl_layer_projs[i](nf) if self.molmcl_layer_projs is not None else nf
                    graph_tokens_i, graph_token_mask_i = to_dense_batch(node_tokens, batch_idx)

                if cache_interpret and nf is not None:
                    try:
                        nf.retain_grad()
                    except Exception:
                        pass
                    layer_node_features_list.append(nf)

                if self.enable_gating and i > 0:
                    alpha_i = torch.sigmoid(self.gate_params[i - 1])
                    if prev_graph_emb is not None and prev_graph_emb.size() == graph_emb_i.size():
                        graph_emb_i = alpha_i * graph_emb_i + (1.0 - alpha_i) * prev_graph_emb
                raw_graph_emb_i = graph_emb_i

                text_layer_idx = self.layer_mapping[i]
                current_text_emb = text_emb_list[text_layer_idx]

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
                layer_graph_emb_list.append(graph_emb_i)
                raw_layer_graph_emb_list.append(raw_graph_emb_i)
                layer_text_emb_list.append(current_text_emb)
        else:
            if hasattr(node_features, "is_floating_point") and (not node_features.is_floating_point()):
                node_features = node_features.float()
            for i, gin_layer in enumerate(self.gnn_layers):
                node_features = gin_layer(node_features, edge_index)
                node_features = F.relu(node_features)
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
                raw_graph_emb_i = graph_emb_i

                # Use new layer mapping logic
                text_layer_idx = self.layer_mapping[i]
                current_text_emb = text_emb_list[text_layer_idx]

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
                layer_graph_emb_list.append(graph_emb_i)
                raw_layer_graph_emb_list.append(raw_graph_emb_i)
                layer_text_emb_list.append(current_text_emb)
        # 3) Prototypes + alignment + classification
        final_logits = None
        layer_fusion_emb_list = []  # Store fused features
        layer_aligned_proto_distances_list = []  # Store aligned prototype distances
        
        prototype_alignment_loss = torch.tensor(0.0, device=self.device)

        for i, (graph_emb_i, text_emb_i) in enumerate(zip(layer_graph_emb_list, layer_text_emb_list)):
            if ablation_mode == "graph_only":
                # Pure Graph bypasses prototype computations as well as their losses.
                layer_fusion_emb_list.append(graph_emb_i)
                layer_aligned_proto_distances_list.append(None)
            elif local_use_alignment_unified:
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
                    g_sim, _ = self._compute_prototype_distances(aligned_graph_emb, unified_proto)
                    t_sim, _ = self._compute_prototype_distances(aligned_text_emb, unified_proto)
                    align_loss_i = self._compute_alignment_loss(g_sim, t_sim)
                    prototype_alignment_loss += align_loss_i
                    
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
                        fusion_emb_i = fused_graph + fused_text
                    up_vec = self.unified_proto_vectors_list[i]

                    # Paper-style alignment: encourage graph/text to agree on prototype distribution

                    if local_enable_modal_proto_alignment:

                        gsim, _ = self._compute_prototype_distances(fused_graph, up_vec)

                        tsim, _ = self._compute_prototype_distances(fused_text, up_vec)

                        alignment_loss_total += self._compute_alignment_loss(gsim, tsim)
                else:
                    if i == len(self.gnn_layers) - 1:
                        fused_graph = self.graph_to_fusion[0](graph_emb_i)
                        fused_text = self.text_to_fusion[0](text_emb_i)
                        if self.concat_fusion_ablation:
                            fusion_emb_i = self.concat_to_fusion[0](torch.cat([graph_emb_i, text_emb_i], dim=-1))
                        else:
                            fusion_emb_i = fused_graph + fused_text
                        up_vec = self.unified_proto_vectors

                        # Paper-style alignment: encourage graph/text to agree on prototype distribution

                        if local_enable_modal_proto_alignment:

                            gsim, _ = self._compute_prototype_distances(fused_graph, up_vec)

                            tsim, _ = self._compute_prototype_distances(fused_text, up_vec)

                            alignment_loss_total += self._compute_alignment_loss(gsim, tsim)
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
                if local_enable_modal_proto_alignment:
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
            elif self.concat_fusion_ablation:
                head_input = self.concat_to_hidden[i](torch.cat([graph_emb_i, text_emb_i], dim=-1))
            else:
                raw_graph_emb_i = raw_layer_graph_emb_list[i] if i < len(raw_layer_graph_emb_list) else graph_emb_i
                if self.prediction_graph_source in {"raw", "graph_raw", "pre_cross"}:
                    head_input = raw_graph_emb_i
                elif self.prediction_graph_source in {"gate", "gated", "gated_raw_cross", "raw_cross_gate"}:
                    gate_context = torch.cat([raw_graph_emb_i, graph_emb_i], dim=-1)
                    gate = self.raw_cross_prediction_gates[i](gate_context)
                    head_input = (1.0 - gate) * raw_graph_emb_i + gate * graph_emb_i
                elif self.prediction_graph_source in {"concat", "concat_raw_cross", "raw_cross_concat"}:
                    head_input = self.raw_cross_prediction_projs[i](torch.cat([raw_graph_emb_i, graph_emb_i], dim=-1))
                else:
                    head_input = graph_emb_i

            if self.enable_multilayer_supervision:
                if (
                    self.prediction_graph_source in {"dual_head_gate", "gated_logits", "raw_cross_logit_gate"}
                    and ablation_mode == "full"
                    and not self.concat_fusion_ablation
                ):
                    raw_input = raw_layer_graph_emb_list[i] if i < len(raw_layer_graph_emb_list) else graph_emb_i
                    raw_input = torch.where(torch.isfinite(raw_input), raw_input, torch.zeros_like(raw_input))
                    cross_input = torch.where(torch.isfinite(graph_emb_i), graph_emb_i, torch.zeros_like(graph_emb_i))
                    raw_logits_i = self.raw_layer_classifiers[i](raw_input)
                    cross_logits_i = self.layer_classifiers[i](cross_input)
                    logit_gate = self.raw_cross_logit_gates[i](torch.cat([raw_input, cross_input], dim=-1))
                    logits_i = (1.0 - logit_gate) * raw_logits_i + logit_gate * cross_logits_i
                else:
                    head_input = torch.where(torch.isfinite(head_input), head_input, torch.zeros_like(head_input))
                    if self.atom_scale:
                        if i not in readout_keys or layer_node_reps_src is None:
                            raise RuntimeError("Missing atom states or text key for this interaction layer")
                        nodes = self.molmcl_layer_projs[i](layer_node_reps_src[self.molmcl_layer_map[i]])
                        logits_i = atom_readout(self.layer_classifiers[i], head_input, readout_keys[i],
                                                nodes, batch_idx, self.atom_scale)
                    else:
                        logits_i = self.layer_classifiers[i](head_input)
                all_layer_logits.append(logits_i)
            else:
                if i == len(self.gnn_layers) - 1:
                    if (
                        self.prediction_graph_source in {"dual_head_gate", "gated_logits", "raw_cross_logit_gate"}
                        and ablation_mode == "full"
                        and not self.concat_fusion_ablation
                    ):
                        raw_input = raw_layer_graph_emb_list[i] if i < len(raw_layer_graph_emb_list) else graph_emb_i
                        raw_input = torch.where(torch.isfinite(raw_input), raw_input, torch.zeros_like(raw_input))
                        cross_input = torch.where(torch.isfinite(graph_emb_i), graph_emb_i, torch.zeros_like(graph_emb_i))
                        raw_logits_i = self.raw_layer_classifiers[-1](raw_input)
                        cross_logits_i = self.layer_classifiers[-1](cross_input)
                        logit_gate = self.raw_cross_logit_gates[-1](torch.cat([raw_input, cross_input], dim=-1))
                        logits_i = (1.0 - logit_gate) * raw_logits_i + logit_gate * cross_logits_i
                    else:
                        head_input = torch.where(torch.isfinite(head_input), head_input, torch.zeros_like(head_input))
                        logits_i = self.layer_classifiers[-1](head_input)
                    all_layer_logits.append(logits_i)

        # cross-layer consistency
        if self.enable_cross_layer_consistency:
            for i in range(len(layer_graph_emb_list) - 1):
                cross_layer_loss_total += self.consistency_mse(
                    layer_graph_emb_list[i], layer_graph_emb_list[i + 1]
                )
            cross_layer_loss_total *= self.cross_layer_alpha

        # Shared trainable softmax aggregation; single-layer mode has no aggregation.
        if self.enable_multilayer_supervision:
            final_logits = aggregate_layer_logits(all_layer_logits, self.layer_aggregation_logits)
        else:
            final_logits = all_layer_logits[-1]

        if (
            self.enable_descriptor_fusion_branch
            and self.descriptor_fusion_encoder is not None
            and descriptor_data is not None
        ):
            descriptor_data = descriptor_data.to(final_logits.device).float()
            descriptor_data = torch.where(
                torch.isfinite(descriptor_data),
                descriptor_data,
                torch.zeros_like(descriptor_data),
            )
            desc_emb = self.descriptor_fusion_encoder(descriptor_data)
            desc_logits = self.descriptor_fusion_head(desc_emb)
            desc_gate = torch.sigmoid(self.descriptor_fusion_gate(desc_emb))
            if self.descriptor_fusion_mode in {"mixture", "mix", "gated_mixture"}:
                final_logits = (1.0 - desc_gate) * final_logits + desc_gate * desc_logits
            else:
                final_logits = final_logits + float(self.descriptor_fusion_scale) * desc_gate * desc_logits

        audit_finite(final_logits, 'final logits', self)
        # 4) Basic contrastive
        inter_class_contrastive_loss = torch.tensor(0.0, device=self.device)
        
        # Only keep inter-class prototype contrastive learning (prototype vs prototype)
        if local_enable_inter_class_contrastive:
            if local_use_alignment_unified:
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

        elif return_paper_losses:
            # Return losses in the paper-style format (unscaled; weights are applied in the trainer)
            paper_align_loss = alignment_loss_total + prototype_alignment_loss + cross_layer_loss_total + finegrained_loss
            paper_proto_loss = inter_class_contrastive_loss
            paper_losses = {
                "align_loss": paper_align_loss,
                "proto_loss": paper_proto_loss,
            }
            return final_logits, paper_losses

        elif return_alignment_loss and return_contrastive_loss:
            return final_logits, layer_graph_emb_list[-1], total_aux_loss
        elif return_alignment_loss:
            return (
                final_logits,
                layer_graph_emb_list[-1],
                alignment_loss_total + prototype_alignment_loss + cross_layer_loss_total + finegrained_loss,
            )
        elif return_contrastive_loss:
            return (
                final_logits,
                layer_graph_emb_list[-1],
                contrast_loss_total + cross_layer_loss_total + finegrained_loss,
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
                text_tokens = text_tokens + graph_to_text_scale * attn_output_text
                attn_output_graph, _ = self.text_to_graph_attn_layers[layer_idx](
                    query=graph_tokens,
                    key=t2g,
                    value=t2g,
                    key_padding_mask=~text_mask,
                    need_weights=False,
                )
                graph_tokens = graph_tokens + text_to_graph_scale * attn_output_graph

            return self._masked_mean(graph_tokens, graph_token_mask), self._masked_mean(text_tokens, text_mask)

        for _ in range(self.multi_round_steps) if self.enable_multi_round_attn else [0]:
            g2t = self.graph_proj_for_text[layer_idx](graph_emb_i).unsqueeze(1)
            t2g = self.text_proj_for_graph[layer_idx](current_text_emb).unsqueeze(1)
            text_query = current_text_emb.unsqueeze(1)
            attn_output_text, _ = self.graph_to_text_attn_layers[layer_idx](query=text_query, key=g2t, value=g2t)
            updated_text_2d = text_query + graph_to_text_scale * attn_output_text
            graph_query = graph_emb_i.unsqueeze(1)
            attn_output_graph, _ = self.text_to_graph_attn_layers[layer_idx](query=graph_query, key=t2g, value=t2g)
            updated_graph_2d = graph_query + text_to_graph_scale * attn_output_graph
            graph_emb_i = updated_graph_2d.squeeze(1)
            current_text_emb = updated_text_2d.squeeze(1)

        if self.atom_scale and readout_keys is not None:
            readout_keys[layer_idx] = t2g  # key used in the final text-to-graph update
        return graph_emb_i, current_text_emb

    def _compute_prototype_distances(self, emb, prototype_vectors):
        xp = torch.mm(emb, prototype_vectors.t())  # [B,P]
        emb_sq = torch.sum(emb**2, dim=1, keepdim=True)
        p_sq = torch.sum(prototype_vectors**2, dim=1).view(1, -1)
        distance = -2.0*xp + emb_sq + p_sq
        min_distances = torch.min(distance, dim=1)[0]
        similarity = torch.log((distance + 1.0)/(distance + self.epsilon))
        return similarity, min_distances

    def _compute_alignment_loss(self, graph_sim, text_sim):
        if graph_sim is None or text_sim is None:
            return torch.tensor(0.0, device=self.device)
        # optional top-k truncation
        if self.enable_sparsify_proto_alignment:
            graph_sim = self._top_k_sparsify(graph_sim, self.proto_top_k)
            text_sim = self._top_k_sparsify(text_sim, self.proto_top_k)
        if self.enable_OT_alignment and SCIPY_AVAILABLE:
            # do Hungarian
            total_loss = 0.0
            B, P = graph_sim.size()
            g_dist = F.softmax(graph_sim, dim=1)
            t_dist = F.softmax(text_sim, dim=1)
            for b in range(B):
                g_vec = g_dist[b]
                t_vec = t_dist[b]
                cost_mat = []
                for i_p in range(P):
                    row_data = [-(g_vec[i_p]*t_vec[j_p]).item() for j_p in range(P)]
                    cost_mat.append(row_data)
                cost_mat = torch.tensor(cost_mat, device=self.device).cpu().numpy()
                row_idx, col_idx = linear_sum_assignment(cost_mat)
                sum_cost = cost_mat[row_idx, col_idx].sum()
                total_loss += sum_cost
            total_loss /= B
            return self.proto_alignment_alpha * torch.tensor(total_loss, device=self.device)
        else:
            # symmetrical KL
            g_dist = F.softmax(graph_sim, dim=1)
            t_dist = F.softmax(text_sim, dim=1)
            kl_gt = F.kl_div((g_dist+1e-8).log(), t_dist, reduction="batchmean")
            kl_tg = F.kl_div((t_dist+1e-8).log(), g_dist, reduction="batchmean")
            return self.proto_alignment_alpha * 0.5*(kl_gt+kl_tg)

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
        """
        Prototype contrastive loss (Paper Eq. (25)-(26) for classification),
        encouraging intra-class compactness and inter-class separability in the prototype space.

        This implementation is **normalized / stabilized** for practical training:
          - Excludes the anchor itself from the denominator (otherwise the self-sim term can dominate
            when temperature is small, making the loss artificially large).
          - Uses log-sum-exp for numerical stability.
          - Averages over valid anchors (those with at least one positive prototype).

        For *classification* (including binary & multilabel classification):
          - P = {p_{c,n}} with C classes and N prototypes per class.
          - Each prototype is an anchor; positives are other prototypes in same class, negatives are all others.
          - L_{c,n} = -log( mean_{n'!=n} exp(sim(p_{c,n}, p_{c,n'})/tau)
                           / sum_{(j,m)!=(c,n)} exp(sim(p_{c,n}, p_{j,m})/tau) )
          - L = mean over anchors.

        For *regression* (Paper): cluster prototypes into 2 pseudo-classes via K-means and apply the same form.
        """
        if unified_proto_vectors is None or proto_class_identity is None:
            return torch.tensor(0.0, device=self.device)

        # Normalize prototypes for cosine similarity
        protos = F.normalize(unified_proto_vectors, dim=1)  # [P, D]
        P = protos.size(0)
        if P < 2:
            return torch.tensor(0.0, device=self.device)

        # Temperature (tau)
        tau = float(getattr(self, "contrastive_temperature", 0.1))
        tau = max(tau, 1e-6)

        class_id = proto_class_identity.to(protos.device)

        # Classification includes multilabel classification in this project
        if str(getattr(self, "task_type", "classification")).lower() in {"classification", "multilabel_classification"}:
            # proto_class_identity is expected as one-hot [P, C]
            same_class_mask = (class_id @ class_id.t()) > 0  # [P, P]
        else:
            # Regression: paper uses K-means to create pseudo-classes
            same_class_mask = self._kmeans_prototype_clustering(unified_proto_vectors, n_clusters=2)

        diag = torch.eye(P, device=protos.device, dtype=torch.bool)
        pos_mask = same_class_mask & (~diag)  # positives exclude self
        denom_mask = ~diag                   # denominator excludes self

        # Similarity matrix (cosine) / tau
        sim = (protos @ protos.t()) / tau  # [P, P]

        # log denominator: log sum exp over all except self
        sim_denom = sim.masked_fill(~denom_mask, float("-inf"))
        log_denom = torch.logsumexp(sim_denom, dim=1)  # [P]

        # log numerator: log mean exp over positives
        pos_count = pos_mask.sum(dim=1)  # [P]
        valid = pos_count > 0
        if valid.sum() == 0:
            return torch.tensor(0.0, device=self.device)

        sim_pos = sim.masked_fill(~pos_mask, float("-inf"))
        log_pos_sum = torch.logsumexp(sim_pos, dim=1)  # [P], -inf if no positives
        log_pos_mean = log_pos_sum[valid] - torch.log(pos_count[valid].float().clamp_min(1.0))

        # loss = -log( pos_mean / denom )
        loss = -(log_pos_mean - log_denom[valid])
        return loss.mean()

    def _kmeans_prototype_clustering(self, prototype_vectors, n_clusters=2):

        from sklearn.cluster import KMeans
        import numpy as np
        
        P = prototype_vectors.size(0)
        
        if P < n_clusters:
            same_class_mask = torch.eye(P, device=prototype_vectors.device).bool()
            return same_class_mask
        
        proto_numpy = prototype_vectors.detach().cpu().numpy()
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(proto_numpy)
        
        cluster_labels = torch.tensor(cluster_labels, device=prototype_vectors.device)
        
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

        if self.local_use_unified:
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
        if self.multi_modal_union_merge and self.local_enable_modal_proto_alignment and (self.text_proto_vectors_list is not None):
            Lg = len(self.graph_proto_vectors_list)
            Lt = len(self.text_proto_vectors_list)
            L = min(Lg, Lt)
            for i in range(L):
                self._multi_modal_union_merge(self.graph_proto_vectors_list, self.text_proto_vectors_list, i, threshold)
        else:
            # fallback to single merges in each layer
            for i in range(len(self.graph_proto_vectors_list)):
                self._merge_prototypes_in_matrix(self.graph_proto_vectors_list, i, threshold)
            if self.local_enable_modal_proto_alignment and self.text_proto_vectors_list is not None:
                for i in range(len(self.text_proto_vectors_list)):
                    self._merge_prototypes_in_matrix(self.text_proto_vectors_list, i, threshold)

    def _merge_protos_single_level(self, threshold):
        # We have self.graph_proto_vectors and self.text_proto_vectors possibly
        if self.multi_modal_union_merge and self.local_enable_modal_proto_alignment and (self.text_proto_vectors is not None):
            self._multi_modal_union_merge_single(threshold)
        else:
            # fallback single merges
            if self.graph_proto_vectors is not None:
                self._merge_prototypes_in_matrix_single(self.graph_proto_vectors, threshold)
            if self.local_enable_modal_proto_alignment and (self.text_proto_vectors is not None):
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
        if self.local_use_unified and prototype_type == "unified":
            if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                if layer_idx<0 or layer_idx>=len(self.unified_proto_vectors_list):
                    layer_idx = len(self.unified_proto_vectors_list)-1
                current_vecs = self.unified_proto_vectors_list[layer_idx]
            else:
                current_vecs = self.unified_proto_vectors
        elif not self.local_use_unified:
            if prototype_type=="graph":
                if self.use_multi_level_proto and self.separate_protos_for_each_layer:
                    if layer_idx<0 or layer_idx>=len(self.graph_proto_vectors_list):
                        layer_idx = len(self.graph_proto_vectors_list)-1
                    current_vecs = self.graph_proto_vectors_list[layer_idx]
                else:
                    current_vecs = self.graph_proto_vectors
            else:
                if not self.local_enable_modal_proto_alignment:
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
