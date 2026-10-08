import math


class WarmupCosineLR:
    """
    Step-based warmup + cosine decay.
    Call sched.step(global_step) each optimizer step.
    """
    def __init__(self, optimizer, warmup_steps: int, max_steps: int, base_lr: float, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_steps = int(warmup_steps)
        self.max_steps = int(max_steps)
        self.base_lr = float(base_lr)
        self.min_lr = float(min_lr)
        # Store each param group's initial LR so LLRD ratios are preserved
        for pg in optimizer.param_groups:
            pg.setdefault("initial_lr", pg["lr"])

    def get_lr(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.base_lr * (step / max(1, self.warmup_steps))
        # cosine from base_lr -> min_lr
        t = (step - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
        t = min(max(t, 0.0), 1.0)
        lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * t))
        return lr

    def step(self, step: int):
        # Compute the schedule's scale factor relative to base_lr
        target_lr = self.get_lr(step)
        scale = target_lr / self.base_lr if self.base_lr > 0 else 0.0
        # Apply scale to each group's initial_lr, preserving LLRD ratios
        for pg in self.optimizer.param_groups:
            pg["lr"] = pg["initial_lr"] * scale
