"""Coconut-style latent reasoning wrapped around the Qwen3.5-9B VLM.

Reference: "Training Large Language Models to Reason in a Continuous Latent Space"
(Hao et al., 2024, a.k.a. Coconut). The official repo is text-only; here we adapt the
mechanism to a multimodal Qwen3.5 (`Qwen3_5ForConditionalGeneration`).

Core idea
---------
A normal CoT sequence is:   [prompt tokens] [reasoning tokens] [answer tokens]
Coconut replaces the reasoning tokens with `n` *latent* steps. At each latent step we do
NOT sample a token; instead we take the model's last-layer hidden state at the current
position and feed it back in as the *input embedding* of the next position (a "continuous
thought"). Only after the latent steps do we resume normal token decoding for the answer.

We mark latent slots with a dedicated placeholder token `<|latent|>`; every occurrence is
a slot whose input embedding is overwritten by the previous position's hidden state during
the forward pass.

Implementation notes for Qwen3.5
--------------------------------
* Vision must be merged into the input embeddings ONCE up front (`_merge_embeds`): the
  inner `.model` can only locate image positions from `input_ids`, but Coconut has to feed
  it `inputs_embeds` (to inject continuous thoughts), so it can no longer merge vision
  itself. The projected 4096-d image features come from `get_image_features(...).pooler_output`
  and are scattered into the image-token slots with `masked_scatter`.
* Layers alternate linear-attention (Gated DeltaNet) and full-attention. Reusing a
  `past_key_values` cache across sub-forwards mutates the linear-attention recurrent/conv
  state IN PLACE, which corrupts autograd. So we run cache-free full forwards over the
  growing prefix instead (see `forward`); sequences are short and latent slots few, so this
  is cheap and keeps a clean gradient path through every fed-back thought.
* Requires `flash-linear-attention` (fla-core) installed — without it the Gated-DeltaNet
  torch fallback kernel emits NaN when the model is sharded across GPUs.
"""
import torch
import torch.nn as nn

LATENT_TOKEN = "<|latent|>"
START_LATENT = "<|start-latent|>"
END_LATENT = "<|end-latent|>"


def add_latent_tokens(tokenizer, model):
    """Add the three latent-control tokens and resize embeddings. Returns their ids."""
    new = [START_LATENT, END_LATENT, LATENT_TOKEN]
    added = tokenizer.add_special_tokens({"additional_special_tokens": new})
    if added > 0:
        model.resize_token_embeddings(len(tokenizer))
    return {t: tokenizer.convert_tokens_to_ids(t) for t in new}


class CoconutQwen(nn.Module):
    """Wraps a Qwen3.5 conditional-generation model to support latent thinking steps."""

    def __init__(self, base_model, latent_id):
        super().__init__()
        self.base = base_model
        self.latent_id = latent_id
        self.lm_head = base_model.lm_head
        self.inner = base_model.model  # Qwen3_5Model (does vision merge + backbone)

    @property
    def config(self):
        return self.base.config

    def gradient_checkpointing_enable(self, **kw):
        self.base.gradient_checkpointing_enable(**kw)

    def get_input_embeddings(self):
        return self.base.get_input_embeddings()

    def _merge_embeds(self, input_ids, pixel_values, image_grid_thw):
        """Build input embeddings with vision features scattered into image-token slots.

        We do the multimodal merge ONCE up front, then run every latent sub-forward on the
        resulting `inputs_embeds`. This is required because the inner model can only locate
        image positions from `input_ids`; once we feed it `inputs_embeds` (as Coconut must,
        to inject continuous thoughts) it can no longer merge vision itself.

        Mirrors `Qwen3_5Model.forward`: the projected (out_hidden_size=4096) image features
        live in `pooler_output`, and are merged via `masked_scatter` on the image-token mask.
        """
        embeds = self.get_input_embeddings()(input_ids)  # (B,T,H)
        if pixel_values is None:
            return embeds
        image_outputs = self.base.get_image_features(pixel_values, image_grid_thw,
                                                     return_dict=True)
        image_embeds = image_outputs.pooler_output  # (num_patches, 4096), already projected
        if isinstance(image_embeds, (list, tuple)):
            image_embeds = torch.cat([e.reshape(-1, e.shape[-1]) for e in image_embeds], dim=0)
        img_mask = (input_ids == self.base.config.image_token_id).unsqueeze(-1)  # (B,T,1)
        img_mask = img_mask.expand_as(embeds).to(embeds.device)
        embeds = embeds.masked_scatter(img_mask, image_embeds.to(embeds.dtype).to(embeds.device))
        return embeds

    def forward(self, input_ids, attention_mask=None, labels=None,
                pixel_values=None, image_grid_thw=None, **kw):
        """Multi-pass latent forward.

        Merge vision once into `inputs_embeds`, then run cache-free forwards that resolve
        each `<|latent|>` slot by feeding back the previous position's hidden state
        (a continuous thought), and finally project to logits.
        """
        B, T = input_ids.shape
        tok_embeds = self._merge_embeds(input_ids, pixel_values, image_grid_thw)  # (B,T,H)

        latent_mask = (input_ids == self.latent_id)  # (B,T)

        # Fast path: no latent slots -> single standard forward (curriculum stage 0 / warmup).
        if not latent_mask.any():
            hs = self.inner(inputs_embeds=tok_embeds, attention_mask=attention_mask,
                            use_cache=False).last_hidden_state
            logits = self.lm_head(hs)
            return self._pack(logits, labels)

        # Ordered latent columns (shared across the batch; rows without a latent here are
        # simply left unchanged by the masked substitution below).
        latent_cols = torch.where(latent_mask.any(dim=0))[0].tolist()

        # Cache-free latent fill (autograd-safe with Qwen's hybrid Gated-DeltaNet layers).
        #
        # Reusing `past_key_values` across sub-forwards mutates the linear-attention
        # recurrent/conv state in place, which corrupts autograd. Instead we run full
        # no-cache forwards over the growing prefix: pass k fills latent slot k with the
        # hidden state that slot k-1 produced, then re-runs the whole prefix so every
        # position sees the updated continuous thought. Sequences here are short (<1k), and
        # the number of latent slots is small (curriculum <= ~10), so this is cheap and,
        # crucially, keeps a clean gradient path through each fed-back thought.
        cur_embeds = tok_embeds  # (B,T,H); we overwrite latent columns as we resolve them
        for k, col in enumerate(latent_cols):
            hs = self.inner(inputs_embeds=cur_embeds, attention_mask=attention_mask,
                            use_cache=False).last_hidden_state
            # feed the hidden state at (col-1) into the latent slot at `col`, out-of-place.
            # (hs may live on a different device than cur_embeds under device_map sharding)
            rows = latent_mask[:, col]                     # (B,) which rows have a latent here
            thought = hs[:, col - 1, :].to(cur_embeds.device)  # (B,H) continuous thought
            new_col = torch.where(rows.to(cur_embeds.device).unsqueeze(-1),
                                  thought.to(cur_embeds.dtype), cur_embeds[:, col, :])
            cur_embeds = torch.cat([cur_embeds[:, :col, :],
                                    new_col.unsqueeze(1),
                                    cur_embeds[:, col + 1:, :]], dim=1)

        # final forward with all latent slots resolved -> logits over full sequence
        hs = self.inner(inputs_embeds=cur_embeds, attention_mask=attention_mask,
                        use_cache=False).last_hidden_state
        logits = self.lm_head(hs)
        return self._pack(logits, labels)

    def _pack(self, logits, labels):
        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1), ignore_index=-100,
            )
        return {"loss": loss, "logits": logits}

    @torch.no_grad()
    def latent_states(self, input_ids, attention_mask=None, pixel_values=None,
                      image_grid_thw=None, n_latent=6):
        """Pool the last-layer hidden states over the `<|latent|>` slots -> (B, H).

        Used by the linear prober / RL probing reward. Runs the latent forward once (which
        resolves the continuous thoughts), then reads the hidden states at the latent slots.
        If a row has no latent slots, pools its final `n_latent` positions instead.
        """
        # resolve continuous thoughts, then take the final hidden pass
        tok_embeds = self._merge_embeds(input_ids, pixel_values, image_grid_thw)
        latent_mask = (input_ids == self.latent_id)
        cur = tok_embeds
        if latent_mask.any():
            cols = torch.where(latent_mask.any(dim=0))[0].tolist()
            for k, col in enumerate(cols):
                hs = self.inner(inputs_embeds=cur, attention_mask=attention_mask,
                                use_cache=False).last_hidden_state
                rows = latent_mask[:, col]
                thought = hs[:, col - 1, :].to(cur.device)
                new_col = torch.where(rows.to(cur.device).unsqueeze(-1),
                                      thought.to(cur.dtype), cur[:, col, :])
                cur = torch.cat([cur[:, :col], new_col.unsqueeze(1), cur[:, col + 1:]], dim=1)
        hs = self.inner(inputs_embeds=cur, attention_mask=attention_mask,
                        use_cache=False).last_hidden_state
        pooled = []
        for b in range(input_ids.size(0)):
            idx = torch.where(latent_mask[b])[0].to(hs.device)
            if idx.numel() == 0:
                idx = torch.arange(hs.size(1) - n_latent, hs.size(1), device=hs.device)
            pooled.append(hs[b, idx, :].mean(dim=0))
        return torch.stack(pooled, dim=0)
