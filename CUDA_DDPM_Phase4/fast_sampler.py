"""DDPM sampler whose complete step lives on the GPU and can be captured as a CUDA graph."""
from contextlib import nullcontext

import torch

import ddpm_fast


def reverse_table(scheduler):
    """[T,4] rows {c_x, c_eps, sigma, 0} for x <- c_x*x - c_eps*eps + sigma*z.

    Built from the scheduler's own tensors, so the maths is identical to Phase 2.
    The division and square root happen here once instead of per pixel per step.
    """
    beta = scheduler.betas.double()
    c_x = scheduler.sqrt_recip_alpha.double()
    c_eps = c_x * beta / scheduler.sqrt_one_minus_alpha_bar.double()
    sigma = scheduler.posterior_variance.double().sqrt()
    sigma[0] = 0.0  # the last step adds no noise
    return torch.stack([c_x, c_eps, sigma, torch.zeros_like(beta)], dim=1).float().contiguous()


class FastSampler:
    """model: any UNet called as model(x, t). autocast: for a model with FP32 weights."""

    @torch.inference_mode()
    def __init__(self, model, scheduler, shape, *, use_graph=True, autocast=False, device="cuda"):
        self.model, self.T, self.autocast = model, scheduler.T, autocast
        self.table = reverse_table(scheduler).to(device)
        # Fixed buffers: a captured graph remembers these exact addresses.
        self.x = torch.zeros(shape, device=device)
        self.t = torch.full((shape[0],), self.T - 1, dtype=torch.long, device=device)
        self.seed = torch.zeros(1, dtype=torch.long, device=device)
        for _ in range(3):  # let cuDNN and the allocator settle first
            self._step()
            self.t.fill_(self.T - 1)
        self.graph = None
        if use_graph:
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._step()

    def _step(self):
        x = self.x if self.autocast else self.x.to(torch.bfloat16)
        # cache_enabled=False: a cached weight cast must not leak out of the graph.
        amp = (torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
               if self.autocast else nullcontext())
        with amp:
            eps = self.model(x, self.t, return_dict=False)[0]
        ddpm_fast.reverse_(self.x, eps.contiguous(), self.table, self.t, self.seed)
        self.t.sub_(1)  # also on the GPU, so the CPU never touches the loop state

    @torch.inference_mode()
    def reset(self, seed=42, initial_noise=None):
        if initial_noise is None:
            g = torch.Generator(self.x.device).manual_seed(seed)
            self.x.normal_(generator=g)
        else:
            self.x.copy_(initial_noise)
        self.seed.fill_(seed)
        self.t.fill_(self.T - 1)

    @torch.inference_mode()
    def run(self, steps):
        for _ in range(steps):
            if self.graph is not None:
                self.graph.replay()
            else:
                self._step()

    @torch.inference_mode()
    def sample(self, seed=42, initial_noise=None):
        self.reset(seed, initial_noise)
        self.run(self.T)
        return self.x.clone()
