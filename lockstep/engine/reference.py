import torch

from lockstep.engine.native import Engine


class ReferenceExecutor(Engine):
    @torch.inference_mode()
    def generate_ids(self, cache, prompt_ids, max_new_tokens=32):
        past = self.to_gpu(cache)
        out = self.forward(prompt_ids, past)
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (tuple, list)) else [eos])
        tokens, logits = ([], [])
        for step in range(max_new_tokens):
            value = self.model.lm_head(out.last_hidden_state[:, -1]).float()[0]
            token = int(value.argmax())
            tokens.append(token)
            logits.append(value.cpu())
            if token in eos or step + 1 == max_new_tokens:
                break
            out = self.forward([token], past)
        return dict(
            tokens=tokens,
            logits=torch.stack(logits),
            text=self.tokenizer.decode(tokens, skip_special_tokens=True),
        )

    @torch.inference_mode()
    def teacher_batch(self, cache, prompts, targets, return_cpu=True):
        result = []
        for prompt, target in zip(prompts, targets):
            past = self.to_gpu(cache)
            out = self.forward(prompt + target[:-1], past)
            logits = self.model.lm_head(out.last_hidden_state[0, len(prompt) - 1 :]).float()
            result.append(logits.cpu() if return_cpu else logits)
            del past, out
        return result

    def prompt_ids(self, prompt, continuation=""):
        return self.probe_tokens(prompt) + self.tokenizer.encode(
            continuation, add_special_tokens=False
        )
