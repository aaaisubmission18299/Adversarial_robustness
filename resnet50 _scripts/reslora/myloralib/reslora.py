# File: scripts_resnet_casia/reslora/myloralib/reslora.py

import copy
import os
import math
import json
import traceback
from collections import defaultdict
from typing import List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

# Relative imports for your local LoRA config and layer implementations:
from .config import ResLoraConfig
from .layers import ResLoraLinear

LORA_STATIC_MODEL = "pytorch_model_lora.bin"
LORA_STATIC_CONFIG = "reslora_config.json"


class ResLoraModel(nn.Module):
    """
    A LoRA wrapper for any torch.nn.Module (e.g. a ResNet backbone). This class:
      1) Takes your base_model (e.g. torchvision.models.resnet50(pretrained=True)).
      2) Freezes every nn.Linear in base_model, and replaces it with ResLoraLinear
         that wraps the original weight + bias and adds low-rank adapters.
      3) Optionally links multiple LoRA adapters in series (if res_flag > 0).
      4) Provides methods to calculate “f‐norm” and “alpha” for selective merging.
      5) Can save/load only the LoRA adapter weights (A/B) to/from a checkpoint.
    After wrapping, only the LoRA adapter parameters (lora_A & lora_B) will 
    have requires_grad=True.
    """

    def __init__(self,
                 base_model: torch.nn.Module,
                 resconfig: ResLoraConfig,
                 epochs: int = -1,
                 model_name: str = "resnet"
                 ):
        """
        Args:
          base_model:  The original network (e.g. torchvision.models.resnet50(pretrained=True)).
          resconfig:   A ResLoraConfig instance specifying rank, alpha, dropout, etc.
          epochs:      (optional) number of training epochs (not used by default).
          model_name:  (optional) name string (here always “resnet”).
        """
        super(ResLoraModel, self).__init__()
        self.resconfig = resconfig
        self.epochs = epochs
        self.model_name = model_name

        # If pre_num is left at -1, treat as “no limit” (very large).
        if self.resconfig.pre_num == -1:
            self.resconfig.pre_num = 999

        # The model we will wrap (e.g. ResNet-50)
        self.base_model = base_model

        # A dictionary to hold lists of all ResLoraLinear modules, keyed by group name
        self.lora_list: Dict[str, List[ResLoraLinear]] = defaultdict(list)
        self.lora_name_list: Dict[str, List[str]] = defaultdict(list)

        # ------------------------------------------------------------
        # Step 1: Freeze all parameters in the original model
        # ------------------------------------------------------------
        for param in self.base_model.parameters():
            param.requires_grad = False

        # ------------------------------------------------------------
        # Step 2: Inject LoRA into every nn.Linear under base_model
        # ------------------------------------------------------------
        # We will loop over all named_modules(); wherever we find an nn.Linear,
        # we replace it in its parent with a ResLoraLinear.
        self.weight_sample = None
        for name, module in self.base_model.named_modules():
            if isinstance(module, nn.Linear):
                # Wrap only the Linear layers that we want to LoRA‐ify.
                # If resconfig.target_modules is nonempty, you can filter by substring.
                # Otherwise, we wrap every Linear unconditionally.
                wrap_this = True
                if self.resconfig.target_modules:
                    # If target_modules is a comma‐separated string, check substrings
                    lower_name = name.lower()
                    wrap_this = any(t.lower() in lower_name
                                    for t in self.resconfig.target_modules.split(","))
                if not wrap_this:
                    continue

                # The “parent” module where this Linear lives:
                parent = self._get_parent(name)
                suffix = name.split(".")[-1]

                # Create a new ResLoraLinear that reuses the old weight & bias
                new_module = ResLoraLinear(
                    old_module=module,
                    resconfig=self.resconfig,
                    name=name
                )

                # If this is the first Linear we wrap, store its weight tensor as a sample
                if self.weight_sample is None:
                    self.weight_sample = module.weight

                # Replace the child in the parent with our new LoRA‐wrapped Linear
                setattr(parent, suffix, new_module)

                # Group by “fold” if using multiple LoRA adapters:
                group_key = suffix  # you could group by layer‐type, but we group by name here
                self.lora_list[group_key].append(new_module)
                self.lora_name_list[group_key].append(name)

        # ------------------------------------------------------------
        # Step 3: If pre_num/res_flag > 0, link LoRA blocks in series
        # ------------------------------------------------------------
        # This sets up “pre_lora” pointers so that multiple LoRA blocks in
        # the same layer group can feed off one another’s “xa” (activation).
        if self.resconfig.res_flag > 0:
            self.concat_loras()

    def concat_loras(self):
        """
        If res_flag > 0, we link together all LoRA blocks in each group so that
        they feed “residual” signals across them. For every group in lora_list,
        if a group has multiple ResLoraLinear modules, we set pre_lora pointers
        so that LoRA B_i can see the activation from LoRA A_{i-1}, etc.
        """
        if self.resconfig.res_flag > 0:
            for group_key, lora_blocks in self.lora_list.items():
                if len(lora_blocks) > 1:
                    # First block has number=0, then each subsequent gets number=i
                    lora_blocks[0].number = 0
                    for i in range(1, len(lora_blocks)):
                        lora_blocks[i].number = i
                        # If shapes match, link the blocks in series:
                        prev = lora_blocks[i - 1]
                        curr = lora_blocks[i]
                        if (curr.in_features == prev.in_features
                                and curr.out_features == prev.out_features):
                            curr.pre_lora = prev
                        else:
                            print(
                                f"Warning: LoRA block '{group_key}' index {i} "
                                f"cannot link to {i - 1} due to shape mismatch: "
                                f"{(curr.in_features, curr.out_features)} vs "
                                f"{(prev.in_features, prev.out_features)}."
                            )

    def unconcat_loras(self):
        """
        If you want to break the chaining, set pre_lora=None for all but the first
        in each group.
        """
        if self.resconfig.res_flag > 0:
            for group_key, lora_blocks in self.lora_list.items():
                if len(lora_blocks) > 1:
                    for i in range(1, len(lora_blocks)):
                        lora_blocks[i].pre_lora = None

    def calculate_froc(self):
        """
        Compute F‐norm (“froc”) and α for each LoRA block in every group.
        This is only meaningful when res_flag in config is 1 or 3.
        """
        if self.resconfig.res_flag not in (1, 3):
            raise NotImplementedError(
                "calculate_froc() only valid for res_flag=1 or 3."
            )

        # Initialize all froc/alpha to -1
        for group_key, lora_blocks in self.lora_list.items():
            for block in lora_blocks:
                block.froc = -1
                block.alpha = -1

        # First pass: compute each block’s froc (via ResLoraLinear.calculate_froc)
        for group_key, lora_blocks in self.lora_list.items():
            for block in lora_blocks:
                block.calculate_froc()
                assert block.froc > 0, f"Error: LoRA block '{group_key}' froc ≤ 0."

        # Second pass: compute each block’s alpha (via ResLoraLinear.calculate_alpha)
        for group_key, lora_blocks in self.lora_list.items():
            for block in lora_blocks:
                block.calculate_alpha()
                assert block.alpha >= 0, f"Error: LoRA block '{group_key}' alpha < 0."

    def _get_parent(self, module_name: str) -> torch.nn.Module:
        """
        Given a dotted module name (e.g. "layer3.5.fc"), return the parent module
        (e.g. self.base_model.layer3[5]).
        """
        pieces = module_name.split(".")
        parent_name = ".".join(pieces[:-1])
        if parent_name == "":
            # If it’s a top‐level child of base_model:
            return self.base_model
        return self.base_model.get_submodule(parent_name)

    def save_checkpoint(self, save_dir: str):
        """
        Save only the LoRA adapter weights (A & B) for all wrapped ResLoraLinear modules.
        We store them under LORA_STATIC_MODEL and store the config under LORA_STATIC_CONFIG.
        """
        os.makedirs(save_dir, exist_ok=True)

        if self.resconfig.rank > 0:
            to_save = {}
            for name, module in self.base_model.named_modules():
                if isinstance(module, ResLoraLinear):
                    # module.loras is a ModuleList of LoraBlock; we save up to cur_lora_index
                    for i in range(module.cur_lora_index + 1):
                        A = copy.deepcopy(module.loras[i].lora_A)
                        B = copy.deepcopy(module.loras[i].lora_B)
                        key_A = f"{name}.loras.{i}.lora_A"
                        key_B = f"{name}.loras.{i}.lora_B"
                        to_save[key_A] = A
                        to_save[key_B] = B

            torch.save(to_save, os.path.join(save_dir, LORA_STATIC_MODEL))

            with open(os.path.join(save_dir, LORA_STATIC_CONFIG), "w") as f:
                json.dump(self.resconfig.__dict__, f, indent=4)
        else:
            # If no LoRA rank, just save the base_model parameters (rarely used)
            torch.save(self.base_model.state_dict(), os.path.join(save_dir, "model_base.pth"))

    @staticmethod
    def load_lora_weights(base_model: torch.nn.Module,
                          lora_dir: str) -> "ResLoraModel":
        """
        Load a base_model (which must already have been wrapped by ResLoraModel)
        from a set of LoRA checkpoint files in lora_dir. Returns the wrapped model
        with adapter weights loaded. Expects:
          - lora_dir/LORA_STATIC_MODEL (a .pth with all A/B tensors)
          - lora_dir/LORA_STATIC_CONFIG (a JSON of the ResLoraConfig)
        Note: base_model must be an instance of ResLoraModel (so that its linear
        layers are already ResLoraLinear). We only load the adapter weights here.
        """
        # Read config JSON
        with open(os.path.join(lora_dir, LORA_STATIC_CONFIG), "r") as f:
            cfg_dict = json.load(f)
        resconfig = ResLoraConfig(**cfg_dict)

        # Instantiate the wrapper anew
        wrapped = ResLoraModel(base_model, resconfig)

        # Load all saved A/B parameters
        checkpoint = torch.load(os.path.join(lora_dir, LORA_STATIC_MODEL))
        missing, unexpected = wrapped.base_model.load_state_dict(checkpoint, strict=False)

        if resconfig.start_index < resconfig.lora_num - 1:
            wrapped.new_epoch()

        return wrapped

    def new_epoch(self) -> int:
        """
        Advance every ResLoraLinear to its next LoRA index. Returns the new index.
        This is used when you want to “activate” the next adapter in sequence.
        """
        last_idx = -100
        for name, module in self.base_model.named_modules():
            if isinstance(module, ResLoraLinear):
                last_idx = module.change_lora()
        self.resconfig.start_index = last_idx
        return last_idx

    def save_lora_checkpoint(self, save_dir: str):
        """
        A variant of save_checkpoint that merges multiple LoRA blocks into a single
        A/B pair per Linear (summing them) before saving, in case you want one final adapter.
        """
        os.makedirs(save_dir, exist_ok=True)

        if self.resconfig.rank > 0:
            merged_state = {}
            for name, module in self.base_model.named_modules():
                if isinstance(module, ResLoraLinear):
                    # Merge all adapter weights up to cur_lora_index:
                    merged_A = None
                    merged_B = None
                    for i in range(module.cur_lora_index + 1):
                        a = module.loras[i].lora_A.detach().clone()
                        b = module.loras[i].lora_B.detach().clone()
                        if merged_A is None:
                            merged_A = a
                            merged_B = b
                        else:
                            merged_A += a
                            merged_B += b
                    # Save under the “0” index:
                    keyA = f"{name}.loras.0.lora_A"
                    keyB = f"{name}.loras.0.lora_B"
                    merged_state[keyA] = merged_A
                    merged_state[keyB] = merged_B

            torch.save(merged_state, os.path.join(save_dir, LORA_STATIC_MODEL))
            with open(os.path.join(save_dir, LORA_STATIC_CONFIG), "w") as f:
                json.dump(self.resconfig.__dict__, f, indent=4)
        else:
            torch.save(self.base_model.state_dict(), os.path.join(save_dir, "model_base.pth"))

    def forward(self, x: torch.Tensor):
        """
        The forward pass simply delegates to the base_model. By construction,
        every Linear in base_model has been replaced by ResLoraLinear, so LoRA
        injections occur at each forward step automatically.
        """
        return self.base_model(x)

    def __call__(self, *args, **kwargs):
        """
        Allow direct module(args) syntax. Under the hood, __call__ invokes forward.
        """
        return self.forward(*args, **kwargs)
